"""Measure how much the compiled reward distinguishes kernels beyond correctness.

Run on archived JSON only. No candidate source is imported or executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from competition.audited_group_math import group_advantage

from .analyze_fresh_eval import load_rows, outcomes
from .analyze_rl_trace import analyze as trace_cost
from .analyze_three_seed_compiled import PANELS, SEEDS

ROOT = Path(__file__).resolve().parent / "results"
ARMS = ("full", "audit", "proxy", "targeted")
PANEL_SIZES = {"fresh": 16, "stress": 16, "novel": 8}


def score(verdict: dict) -> float:
    """Independently reconstruct compiled2 and cross-check it against training logs."""
    if (verdict["benchmark_baseline"], verdict["gate"], verdict["n_tests"]) != (
        "compiled", "triton-v2-cudagraph", 3
    ):
        raise ValueError("Unexpected verifier or test count")
    if not verdict["all_pass"]:
        return 0.0
    speedup = verdict["geom_speedup"]
    if verdict["n_pass"] != 3 or not verdict["triton_launches"] or not math.isfinite(speedup) or speedup <= 0:
        raise ValueError("Incomplete timing or correctness evidence")
    return 0.25 + 0.75 * min(1.0, max(0.0, math.log2(speedup)))


def training() -> dict:
    costs = {}
    full_vectors, binary_vectors, all_pass = [], [], []
    spans = []
    repeats = defaultdict(list)
    prompts = ROOT / "release-data-compiled2" / "selected_rl_prompts.jsonl"
    selected = {json.loads(line)["case"] for line in prompts.read_text(encoding="utf-8").splitlines()}
    if len(selected) != 31:
        raise ValueError("Unexpected released prompt count")
    for seed in SEEDS:
        order = None
        for arm in ARMS:
            folder = ROOT / f"frontier-rl-modal-compiled2-{arm}-s{seed}-60"
            run = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
            selection = run["selection"]
            if (
                run["seed"], run["arm"], run["reward_objective"], selection["selected"],
                selection["mixed_correctness"], selection["speed_gap"]
            ) != (seed, arm, "compiled2", 31, 26, 5):
                raise ValueError(f"Unexpected training configuration in {folder}")
            if {row["case"] for row in selection["cases"]} != selected:
                raise ValueError("Run selection differs from released data")
            path = folder / "trace.jsonl"
            trace = trace_cost(path)
            groups = [g for line in path.read_text(encoding="utf-8").splitlines() for g in json.loads(line)["groups"]]
            cases = [g["case"] for g in groups]
            if (trace["arm"] != arm or trace["steps"] != 60 or not set(cases) <= selected
                    or sorted(Counter(cases).values()) != [2] * 30 or (order is not None and cases != order)):
                raise ValueError(f"Training case sequence mismatch in {folder}")
            order = cases
            costs[f"{arm}-{seed}"] = {"unused_selected_cases": sorted(selected - set(cases)),
                                      "summed_verifier_s": trace["summed_verifier_s"],
                                      "full_calls": trace["full_calls"]}
            for group in groups:
                for item in group["full"]:
                    if not math.isclose(item["reward"], score(item["verdict"]), abs_tol=1e-10):
                        raise ValueError("Reconstructed reward differs from logged reward")
                if arm != "full" or group["degenerate"]:
                    continue
                rewards = np.array([item["reward"] for item in group["full"]])
                actual = group_advantage(rewards, 0.01)
                if not np.allclose(actual, group["corrected_advantage"], atol=1e-10, rtol=0):
                    raise ValueError("Logged full advantages differ from replay")
                full_vectors.append(actual)
                binary_vectors.append(group_advantage(0.25 * (rewards > 0), 0.01))
                all_pass.append(bool(np.all(rewards > 0)))
                by_source = {digest: item["verdict"]["geom_speedup"] for digest, item in
                             zip(group["source_hashes"], group["full"], strict=True) if item["verdict"]["all_pass"]}
                for digest, speed in by_source.items():
                    repeats[group["case"], digest].append(speed)
                if all_pass[-1]:
                    spans.append(max(by_source.values()) - min(by_source.values()))
    full, binary = np.array(full_vectors), np.array(binary_vectors)
    residual = np.square(full - binary).sum(axis=1)
    repeated = [max(values) - min(values) for values in repeats.values() if len(values) > 1]
    return {
        "cost_by_run": costs,
        "full_nondegenerate_groups": len(full),
        "full_all_correct_groups": sum(all_pass),
        "median_all_correct_speedup_range": statistics.median(spans),
        "max_all_correct_speedup_range": max(spans),
        "repeated_case_source_keys": len(repeated),
        "median_repeat_speedup_range": statistics.median(repeated),
        "all_correct_fraction_of_squared_residual": float(residual[all_pass].sum() / residual.sum()),
        "squared_residual_over_full_squared_norm": float(residual.sum() / np.square(full).sum()),
        "full_vs_oracle_binary_cosine": float(np.vdot(full, binary) / (np.linalg.norm(full) * np.linalg.norm(binary))),
    }


def summarize(rows: dict) -> dict:
    counts = [outcomes(row) for row in rows.values()]
    return {
        "draws": len(rows),
        "correct": sum(c[0] for c in counts),
        "fast_105": sum(c[1] for c in counts),
        "fast_150": sum(c[2] for c in counts),
        "mean_compiled2": statistics.mean(score(r["verdict"]) for r in rows.values()),
    }


def paired(audit: dict, other: dict) -> dict:
    buckets = Counter()
    delta = Counter()
    for key, row in audit.items():
        reference = other[key]
        a, b = score(row["verdict"]), score(reference["verdict"])
        if a and b:
            category = "identical" if row["source_sha256"] == reference["source_sha256"] else "different"
        elif a or b:
            category = "audit_only" if a else "other_only"
        else:
            category = "both_failed"
        buckets[category] += 1
        delta[category] += (a - b) / len(audit)
    return {"pairs": dict(buckets), "mean_reward_delta_contributions": dict(delta),
            "mean_reward_delta": sum(delta.values()), "audit": summarize(audit), "other": summarize(other)}


def panel_report(panel: str) -> dict:
    data = {}
    contract = None
    for arm in ("base", *ARMS):
        for seed in SEEDS[:1] if arm == "base" else SEEDS:
            folder = ROOT / f"frontier-eval-{panel}-modal-compiled2-{arm}-s{seed}-60"
            if not folder.exists() and arm in ("proxy", "targeted"):
                continue
            metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            label = "base" if arm == "base" else "adapter"
            if (metadata["panel"], metadata["temperature"], metadata["top_p"], metadata["benchmark_baseline"]) != (
                panel, 0.8, 0.95, "compiled"
            ):
                raise ValueError(f"Mismatched evaluation settings in {folder}")
            checkpoint = f"frontier-rl-modal-compiled2-{arm}-s{seed}-60/adapter/checkpoint-60"
            if arm != "base" and not metadata["adapter"].endswith("/" + checkpoint):
                raise ValueError(f"Unexpected adapter in {folder}")
            rows = load_rows(folder / f"{label}.jsonl")
            signature = (metadata["panel_sha256"], metadata["base"],
                         {key: (row["family"], row["prompt_sha256"]) for key, row in rows.items()})
            if len(rows) != 3 * PANEL_SIZES[panel] or (contract is not None and signature != contract):
                raise ValueError(f"Unmatched prompts, seeds or warm start in {folder}")
            contract = signature
            for row in rows.values():
                if (row["label"] != label or row.get("turns", 1) != 1
                        or hashlib.sha256(row["source"].encode()).hexdigest() != row["source_sha256"]):
                    raise ValueError(f"Invalid evaluation source or turn in {folder}")
            if arm == "base":
                warm = rows
            else:
                data[arm, seed] = rows
    comparisons = {}
    for arm in ("full", "proxy", "targeted", "warm"):
        seeds = [seed for seed in SEEDS if arm == "warm" or (arm, seed) in data]
        left, right = {}, {}
        for seed in seeds:
            for key, row in data["audit", seed].items():
                left[seed, key] = row
                right[seed, key] = warm[key] if arm == "warm" else data[arm, seed][key]
        if seeds:
            comparisons[arm] = {"training_seeds": seeds, **paired(left, right)}
    return {"warm_once": summarize(warm), "audit_vs": comparisons,
            "by_run": {f"{arm}-{seed}": summarize(rows) for (arm, seed), rows in data.items()}}


def main() -> None:
    report = {"training": training(), "panels": {panel: panel_report(panel) for panel in PANELS},
              "scope": "Archived one-turn draws. Warm reused across paired training seeds. "
                       "Binary replay uses full correctness labels. No model was retrained."}
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
