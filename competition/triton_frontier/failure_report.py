"""Validate matched final adapters and estimate transfer on three separate formula panels."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import failure_eval_panel as panel
from .coverage_report import ARMS, BOOTSTRAPS, DEVICE, MODEL, STEPS, _difference, _passed, _read, _seconds, _sha

ROOT = Path(__file__).resolve().parent / "results/failure-v1"
SEEDS = (841, 842, 843)


def checkpoint(arm, seed):
    return f"/mnt/checkpoints/frontier-rl-modal-failure-{arm}-s{seed}-{STEPS}/adapter/checkpoint-{STEPS}"


def _train(doc, arm, seed):
    manifest, result = doc["manifest"], doc["result"]
    expected = {"seed": seed, "data_seed": seed, "max_steps": STEPS, "max_turns": 1,
                "num_generations": 4, "model_name_or_path": f"/mnt/checkpoints/{MODEL}"}
    if (any((d["arm"], d["seed"], d["steps"], d["turns"]) != (arm, seed, STEPS, 1) for d in (manifest, result))
            or result["checkpoint"] != checkpoint(arm, seed) or doc["hardware"] != [DEVICE] * 2
            or not doc["call"] or not doc["revision"] or doc["revision"] != manifest["source_sha"]
            or not re.fullmatch("[0-9a-f]{64}", doc["weights_sha256"]) or manifest["reward_objective"] != "coverage"
            or manifest["model"]["total_weight_bytes"] != 8044982000 or len(doc["trace"]) != STEPS
            or any(manifest["config"][k] != v for k, v in expected.items())):
        raise ValueError(f"Training identity mismatch for {arm}-{seed}")
    order = []
    for step, row in enumerate(doc["trace"]):
        if row["step"] != step or row["arm"] != arm or len(row["groups"]) != 2:
            raise ValueError(f"Invalid step at {arm}-{seed}/{step}")
        for index, group in enumerate(row["groups"]):
            if ((group["step"], group["arm"], group["group"]) != (step, arm, index) or not group["case"]
                    or len(group["sources"]) != 4 or group["source_hashes"] != list(map(_sha, group["sources"]))):
                raise ValueError(f"Invalid group at {arm}-{seed}/{step}/{index}")
            order.append(group["case"])
    return order


def validate_draw(doc, key, weights, cases):
    """Check the identity and multiplicity of every sampled source without deduplication."""
    if (doc["key"] != key or doc["panel"] != panel.DIGEST or doc["weights_sha256"] != weights
            or doc["device"] != DEVICE or doc["model"] != MODEL or not doc["call"] or not doc["revision"]
            or doc["decoding"] != panel.decoding() or len(doc["records"]) != len(cases)):
        raise ValueError(f"Draw identity mismatch for {key}")
    batches = []
    for case, record in zip(cases, doc["records"], strict=True):
        i, siblings = case["id"], record["siblings"]
        if (record["id"] != i or record["prompt_sha256"] != case["prompt_sha256"]
                or record["seed"] != panel.SEED + i - i % panel.BATCH_SIZE or len(siblings) != panel.DRAWS
                or any(_sha(r["source"]) != r["digest"] or type(r["truncated"]) is not bool for r in siblings)):
            raise ValueError(f"Changed prompt, seed or source at {key}/{i}")
        batches.append(siblings)
    return batches


def has_fault(verdicts):
    signs = ("illegal memory", "device-side assert", "cuda error", "misaligned address", "out of memory")
    return any(v["n_tests"] == 0 or any(s in str(v).lower() for s in signs) for v in verdicts)


def validate_grade(doc, seed, i, needed):
    """Check the entire union and require isolated reruns of a faulted GPU batch."""
    original, outcomes = doc["faulted_batch"], doc["outcomes"]
    if (doc["id"] != i or doc["seed"] != seed or doc["panel"] != panel.DIGEST or doc["device"] != DEVICE
            or not doc["call"] or not doc["revision"] or set(outcomes) != set(needed)
            or (original is not None and (set(original) != set(needed) or not has_fault(original.values())))
            or (original is None and has_fault(outcomes.values()))):
        raise ValueError(f"Scoring identity, candidates or fault recovery mismatch at {seed}/{i}")
    verdicts = {h: _passed(v) for h, v in outcomes.items()}
    if any(v["all_pass"] != verdicts[h] for h, v in outcomes.items()):
        raise ValueError(f"Missing Triton launch at {seed}/{i}")
    return verdicts


def _grade(root, seed, draws, cases, repeated):
    scores = {arm: [] for arm in ("warm", *ARMS)}
    elapsed, unique, retries, sessions = 0.0, 0, [], len(cases)
    for case in cases:
        i = case["id"]
        doc = _read(root / f"verify-{seed}" / f"{i:03d}.json")
        batches = {a: draws["warm" if a == "warm" else f"{a}-{seed}"][i] for a in scores}
        needed = {s["digest"] for batch in batches.values() for s in batch}
        verdicts = validate_grade(doc, seed, i, needed)
        for digest, label in verdicts.items():
            if repeated.setdefault((i, digest), label) != label:
                raise ValueError(f"Changed GPU grade across seeds at {seed}/{i}/{digest}")
        if doc["faulted_batch"] is not None:
            retries.append(i)
            sessions += len(needed)
        elapsed += _seconds(doc["elapsed"])
        unique += len(needed)
        for arm, batch in batches.items():
            scores[arm].append([verdicts[s["digest"]] for s in batch])
    return scores, {"unique_sources": unique, "verifier_s": elapsed, "fault_retries": retries,
                    "sessions": sessions}


def _contrasts(names, width, values, seeds):
    clusters = list(dict.fromkeys(names))
    if not names or names != [name for name in clusters for _ in range(width)]:
        raise ValueError("Formula clusters must be contiguous and balanced")
    sampling = np.random.default_rng(panel.SEED).integers(len(clusters), size=(BOOTSTRAPS, len(clusters)))
    return {
        f"{left}_vs_{right}": _difference(values[left], values[right], seeds, clusters, sampling)
        for left, right in (("full", "warm"), ("audit", "warm"), ("proxy", "warm"),
                            ("audit", "full"), ("proxy", "full"), ("audit", "proxy"))
    }


def _panel_report(split, cases, draws, scores, seeds):
    ids = [c["id"] for c in cases if c["split"] == split]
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
    names = [cases[i]["family" if split == "fused" else "name"] for i in ids]
    width = len(panel.coverage.WIDTH) if split == "fused" else 1
    differences = _contrasts(names, width, values, seeds)
    if split == "target":
        families = [cases[i]["family"] for i in ids]
        grouped = _contrasts(families, len(panel.failure_data.EVAL_SHAPES), values, seeds)
        for key, contrast in differences.items():
            contrast["family_ci95"] = grouped[key]["ci95"]
            contrast["per_family"] = grouped[key]["per_formula"]
    interval = "family_ci95" if split == "target" else "ci95"
    return {
        "prompts": len(ids), "clusters": len(set(names)), "counts": counts, "rates": rates,
        "warm_correct_by_seed": {str(s): int(values["warm"][i].sum()) for i, s in enumerate(seeds)},
        "warm_regrade_disagreements": int(np.count_nonzero(values["warm"] != values["warm"][0])),
        "differences": differences,
        "positive_full_gain": rates["full"] > rates["warm"],
        "audit_matches_or_exceeds_full": rates["audit"] >= rates["full"],
        "no_loss_interval": interval,
        "audit_lower_bound_nonnegative": differences["audit_vs_full"][interval][0] >= 0,
    }


def build_report(root: Path, seeds: list[int]) -> dict:
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(SEEDS):
        raise ValueError("Specify a nonempty subset of the registered seeds")
    if panel.panel_sha() != panel.DIGEST:
        raise ValueError("Changed evaluation panel")
    cases = [panel.case(i) for i in range(panel.COUNT)]
    draws = {"warm": validate_draw(_read(root / "draw-warm.json"), "warm", None, cases)}
    runs, scores, evaluation, repeated = {}, {}, {}, {}
    weights = set()
    for seed in seeds:
        orders = []
        for arm in ARMS:
            key = f"{arm}-{seed}"
            doc = _read(root / f"train-{key}.json")
            order = _train(doc, arm, seed)
            orders.append(order)
            digest = doc["weights_sha256"]
            if digest in weights:
                raise ValueError(f"Repeated adapter at {key}")
            weights.add(digest)
            runs[key] = {"weights_sha256": digest, "revision": doc["revision"], "groups": len(order),
                         "distinct_prompts": len(set(order))}
            draws[key] = validate_draw(_read(root / f"draw-{key}.json"), key, digest, cases)
        if any(order != orders[0] for order in orders[1:]):
            raise ValueError(f"Unmatched training case order at {seed}")
        scores[seed], evaluation[str(seed)] = _grade(root, seed, draws, cases, repeated)
    return {
        "panel": panel.DIGEST, "seeds": seeds, "training": runs, "evaluation": evaluation,
        "distinct_eval_pairs": len(repeated),
        "bootstrap": {"samples": BOOTSTRAPS, "seed": panel.SEED,
                      "unit": "Paired averages over training seeds, resampling external formulas, fused families "
                              "or target prompts. Target family_ci95 resamples the four related prompt families."},
        "panels": {s: _panel_report(s, cases, draws, scores, seeds) for s in ("external", "fused", "target")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    report = build_report(ROOT, seeds)
    path = ROOT / f"report-{'-'.join(map(str, seeds))}.json"
    path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"{path}\n")


if __name__ == "__main__":
    main()
