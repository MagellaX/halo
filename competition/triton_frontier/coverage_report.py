"""Check archived coverage GRPO runs and estimate paired transfer at the formula level."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from competition.audited_group_math import group_advantage

from . import coverage_data as training
from . import coverage_eval_panel as panel

ROOT = Path(__file__).resolve().parent / "results/coverage-v1"
ARMS = ("full", "proxy", "audit")
STEPS = 24
DEVICE = "NVIDIA H200"
MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
PANEL_SHA = "d40570075e57c7f50ed7083122bc9bd84f4bfbe71e551706ed532516ebc52744"
SELECTION_SHA = "139cc0c4cadf700b34549f016ed767bdcc1996adf5130c547dc7a5b1f940e5cd"
BOOTSTRAPS = 20000


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _seconds(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid timing")
    return value


def _passed(verdict):
    if (verdict["n_tests"] != 3 or not 0 <= verdict["n_pass"] <= 3
            or verdict["all_pass"] is not (verdict["n_pass"] == 3)
            or "out of memory" in str(verdict).lower()
            or (verdict["all_pass"] and (verdict.get("error") or verdict.get("test_errors")))):
        raise ValueError("Invalid GPU verdict")
    return verdict["all_pass"] and verdict["triton_launches"] > 0


def _training_group(group, arm, seed, step, specs):
    case = group["case"]
    hashes = [_sha(s) for s in group["sources"]]
    unique = len(set(hashes))
    active = unique > 1
    if (case not in specs or group["arm"] != arm or group["step"] != step or group["group"] != 0
            or group["reward_objective"] != "coverage" or group["source_hashes"] != hashes
            or len(hashes) != 4 or group["unique_sources"] != unique or group["degenerate"] == active):
        raise ValueError(f"Invalid group at {arm}-{seed}/{step}")
    proxy = group["proxy"]
    if (proxy is not None) != (active and arm != "full"):
        raise ValueError("Unexpected CPU session")
    risk = False
    cheap = np.zeros(4)
    if proxy is not None:
        rows = proxy["results"]
        if (not proxy["session_ok"] or proxy["test"] != specs[case] or len(rows) != 4
                or any(type(r["passed"]) is not bool or (r["passed"] and not r["interpreted_launches"]) for r in rows)
                or len(set(zip(hashes, ((r["passed"], r["risk"]) for r in rows), strict=True))) != unique):
            raise ValueError("Invalid CPU session")
        risk = any(r["risk"] and r["passed"] for r in rows)
        cheap = np.array([r["passed"] for r in rows], dtype=float)
    probability = {"full": 1.0, "proxy": 0.0, "audit": 0.6 if risk else 0.1}[arm] if active else 0.0
    coin = int(_sha(f"triton-frontier-audit-v1:{seed}:{step}:0:{case}")[:16], 16) / 2**64
    audited = coin < probability if 0 < probability < 1 else probability == 1
    full = group["full"]
    if (group["audit_probability"] != probability or group["audited"] != audited
            or group["full_sessions"] != int(audited) or group["full_calls"] != unique * int(audited)
            or len(full) != 4 * int(audited) or sum(v["verifier_s"] for v in full) != group["full_batch_s"]):
        raise ValueError("Audit selection or verifier accounting mismatch")
    expected = group_advantage(cheap, 0.01)
    truth = np.zeros(4)
    if audited:
        truth = np.array([_passed(item["verdict"]) for item in full], dtype=float)
        if (truth.tolist() != [item["reward"] for item in full]
                or len(set(zip(hashes, truth.tolist(), strict=True))) != unique):
            raise ValueError("Coverage reward mismatch")
        expected += (group_advantage(truth, 0.01) - expected) / probability
    if len(group["corrected_advantage"]) != 4 or not np.allclose(expected, group["corrected_advantage"], atol=1e-9, rtol=0):
        raise ValueError("Incorrect group advantage")
    compared = audited and proxy is not None
    return {
        "steps": 1, "nonzero_advantage_steps": int(np.any(expected)), "degenerate_steps": int(not active),
        "unique_sources": unique, "eligible_groups": int(active), "risky_groups": int(risk),
        "expected_sessions": probability, "full_sessions": int(audited), "full_calls": group["full_calls"],
        "full_batch_s": _seconds(group["full_batch_s"]) if audited else 0.0,
        "full_batch_wall_s": _seconds(group["full_batch_wall_s"]) if audited else 0.0,
        "proxy_sessions": int(proxy is not None), "proxy_s": _seconds(proxy["wall_s"]) if proxy else 0.0,
        "paired_draws": 4 * int(compared), "false_passes": int(sum(cheap > truth)) if compared else 0,
        "false_rejects": int(sum(cheap < truth)) if compared else 0,
        "different_top_sets": int(compared and not np.array_equal(cheap == cheap.max(), truth == truth.max())),
    }


def _sum_rows(rows):
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def _train(doc, arm, seed, specs):
    manifest, result = doc["manifest"], doc["result"]
    config = manifest["config"]
    required = {"seed": seed, "data_seed": seed, "max_steps": STEPS, "max_turns": 1,
                "learning_rate": 5e-6, "lora_r": 16, "rollout_temperature": 0.8, "rollout_top_p": 0.95,
                "num_generations": 4, "rollout_max_tokens": 1024, "model_name_or_path": f"/mnt/checkpoints/{MODEL}"}
    if (any((d["arm"], d["seed"], d["steps"], d["turns"]) != (arm, seed, STEPS, 1) for d in (manifest, result))
            or not doc["call"] or doc["revision"] != manifest["source_sha"] or doc["hardware"] != [DEVICE] * 2
            or not re.fullmatch("[0-9a-f]{64}", doc["weights_sha256"]) or manifest["reward_objective"] != "coverage"
            or manifest["model"]["total_weight_bytes"] != 8044982000
            or _sha(json.dumps(manifest["selection"], sort_keys=True)) != SELECTION_SHA
            or any(config[k] != value for k, value in required.items()) or len(doc["trace"]) != STEPS):
        raise ValueError(f"Training identity mismatch for {arm}-{seed}")
    order, group_metrics = [], []
    for step, row in enumerate(doc["trace"]):
        if row["step"] != step or row["arm"] != arm or len(row["groups"]) != 1:
            raise ValueError("Missing or repeated training step")
        group = row["groups"][0]
        order.append(group["case"])
        group_metrics.append(_training_group(group, arm, seed, step, specs))
    norms = {r["step"]: r["grad_norm"] for r in doc["history"] if r.get("grad_norm") is not None}
    if any(v < 0 or not math.isfinite(v) for v in norms.values()):
        raise ValueError("Invalid gradient norms")
    stats = _sum_rows(group_metrics)
    stats.update(wall_s=_seconds(result["wall_s"]), modal_wall_s=_seconds(result["modal_wall_s"]),
                 verifier_s=stats["full_batch_s"] + stats["proxy_s"], observed_grad_steps=len(norms),
                 nonzero_grad_steps=sum(v > 0 for v in norms.values()) if set(norms) == set(range(1, STEPS + 1)) else None)
    return stats, order


def _draws(doc, key, weights, cases):
    if (doc["key"] != key or doc["panel"] != PANEL_SHA or doc["weights_sha256"] != weights
            or doc["device"] != DEVICE or doc["model"] != MODEL or not doc["call"] or len(doc["records"]) != len(cases)):
        raise ValueError(f"Draw identity mismatch for {key}")
    batches = []
    for case, record in zip(cases, doc["records"], strict=True):
        i, siblings = case["id"], record["siblings"]
        if (record["id"] != i or record["prompt_sha256"] != case["prompt_sha256"]
                or record["seed"] != panel.SEED + (i // 8) * 8 or len(siblings) != panel.DRAWS
                or any(_sha(r["source"]) != r["digest"] or type(r["truncated"]) is not bool for r in siblings)):
            raise ValueError(f"Changed prompt, seed or source at {key}/{i}")
        batches.append(siblings)
    return batches


def _grade(root, seed, draws, cases):
    keys = ["warm", *(f"{arm}-{seed}" for arm in ARMS)]
    scores = {arm: [] for arm in ("warm", *ARMS)}
    elapsed, unique = 0.0, 0
    for case in cases:
        i = case["id"]
        doc = _read(root / f"verify-{seed}" / f"{i:03d}.json")
        needed = {s["digest"] for key in keys for s in draws[key][i]}
        if (doc["id"] != i or doc["panel"] != PANEL_SHA or doc["device"] != DEVICE or not doc["call"]
                or set(doc["outcomes"]) != needed):
            raise ValueError(f"Scoring identity or candidate union mismatch at {seed}/{i}")
        elapsed += _seconds(doc["elapsed"])
        unique += len(needed)
        verdicts = {k: _passed(v) for k, v in doc["outcomes"].items()}
        for arm, key in zip(scores, keys, strict=True):
            scores[arm].append([verdicts[s["digest"]] for s in draws[key][i]])
    return scores, {"unique_sources": unique, "verifier_s": elapsed, "sessions": len(cases)}


def _difference(a, b, seeds, clusters, sampling):
    """Average across matched training seeds before resampling whole formulas."""
    diff = a - b
    cluster_delta = diff.reshape(len(seeds), len(clusters), -1).mean(axis=(0, 2))
    interval = np.quantile(cluster_delta[sampling].mean(axis=1), [0.025, 0.975])
    return {
        "delta": float(diff.mean()), "ci95": interval.tolist(),
        "per_seed": {str(s): float(diff[i].mean()) for i, s in enumerate(seeds)},
        "per_formula": dict(zip(clusters, cluster_delta.tolist(), strict=True)),
        "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()), "disagreements": int(np.count_nonzero(diff)),
        "formulas_up": int((cluster_delta > 0).sum()), "formulas_down": int((cluster_delta < 0).sum()),
    }


def _panel_report(split, cases, draws, scores, seeds):
    ids = [c["id"] for c in cases if c["split"] == split]
    names = [cases[i]["name" if split == "external" else "family"] for i in ids]
    clusters = list(dict.fromkeys(names))
    if names != [name for name in clusters for _ in range(1 if split == "external" else len(panel.WIDTH))]:
        raise ValueError("Formula clusters must be contiguous and balanced")
    sampling = np.random.default_rng(panel.SEED).integers(len(clusters), size=(BOOTSTRAPS, len(clusters)))
    values = {arm: np.asarray([scores[s][arm] for s in seeds], dtype=int)[:, ids, :] for arm in ("warm", *ARMS)}
    rates = {arm: float(matrix.mean()) for arm, matrix in values.items()}
    counts = {}
    for key, batches in draws.items():
        arm, _, seed = key.partition("-")
        matrix = values[arm][seeds.index(int(seed)) if seed else 0]
        counts[key] = {
            "correct": int(matrix.sum()), "draws": int(matrix.size), "any_correct_prompts": int(matrix.any(1).sum()),
            "unique_sources": sum(len({s["digest"] for s in batches[i]}) for i in ids),
            "truncated": sum(s["truncated"] for i in ids for s in batches[i]),
        }
    differences = {
        f"{left}_vs_{right}": _difference(values[left], values[right], seeds, clusters, sampling)
        for left, right in (("full", "warm"), ("audit", "warm"), ("proxy", "warm"),
                            ("audit", "full"), ("proxy", "full"), ("audit", "proxy"))
    }
    return {
        "prompts": len(ids), "clusters": len(clusters), "counts": counts, "rates": rates,
        "ranks": {a: 1 + sum(v > rates[a] for v in rates.values()) for a in rates},
        "warm_correct_by_seed": {str(s): int(values["warm"][i].sum()) for i, s in enumerate(seeds)},
        "warm_regrade_disagreements": int(np.count_nonzero(values["warm"] != values["warm"][0])),
        "differences": differences,
        "positive_full_gain": rates["full"] > rates["warm"],
        "audit_matches_or_exceeds_full": rates["audit"] >= rates["full"],
        "audit_lower_bound_nonnegative": differences["audit_vs_full"]["ci95"][0] >= 0,
    }


def build_report(root: Path, seeds: list[int]) -> dict:
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= {831, 832, 833}:
        raise ValueError("Specify a nonempty subset of the registered seeds")
    if panel.panel_sha() != PANEL_SHA or training.panel.panel_sha() != training.PANEL:
        raise ValueError("Changed coverage panel")
    cases = [panel.case(i) for i in range(panel.COUNT)]
    specs = {item["name"]: {**training.probe(item)[0], "rows": 4}
             for item in map(training.panel.case, training.MIXED)}
    draws = {"warm": _draws(_read(root / "draw-warm.json"), "warm", None, cases)}
    runs, scores, evaluation = {}, {}, {}
    for seed in seeds:
        orders = []
        for arm in ARMS:
            key = f"{arm}-{seed}"
            doc = _read(root / f"train-{key}.json")
            stats, order = _train(doc, arm, seed, specs)
            orders.append(order)
            runs[key] = {**stats, "weights_sha256": doc["weights_sha256"], "revision": doc["revision"],
                         "lora_rank": 16, "distinct_prompts": len(set(order))}
            draws[key] = _draws(_read(root / f"draw-{key}.json"), key, doc["weights_sha256"], cases)
        if any(order != orders[0] for order in orders[1:]):
            raise ValueError(f"Unmatched training case order at {seed}")
        scores[seed], evaluation[str(seed)] = _grade(root, seed, draws, cases)
    totals = {}
    for arm in ARMS:
        rows = [runs[f"{arm}-{s}"] for s in seeds]
        totals[arm] = {k: sum(row[k] for row in rows) if all(row[k] is not None for row in rows) else None
                       for k in rows[0] if k not in {"weights_sha256", "revision", "distinct_prompts", "lora_rank"}}
        totals[arm]["lora_rank"] = 16
    for stats in totals.values():
        stats["fraction_of_full"] = {k: stats[k] / totals["full"][k] if totals["full"][k] else None
                                     for k in ("full_sessions", "full_calls", "verifier_s", "wall_s", "modal_wall_s")}
    return {
        "panel": PANEL_SHA, "seeds": seeds, "training": runs, "totals": totals, "evaluation": evaluation,
        "bootstrap": {"samples": BOOTSTRAPS, "seed": panel.SEED,
                      "unit": "Formula, paired across arms and averaged over the observed training seeds"},
        "panels": {split: _panel_report(split, cases, draws, scores, seeds) for split in ("external", "fused")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    report = build_report(ROOT, seeds)
    path = ROOT / f"report-{'-'.join(map(str, seeds))}.json"
    path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"{path}\n")


if __name__ == "__main__":
    main()
