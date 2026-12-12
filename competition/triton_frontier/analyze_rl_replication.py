"""Summarize paired RL quality and verifier work across independent training seeds."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from .analyze_fresh_eval import compare, load_rows, outcomes
from .analyze_rl_trace import analyze


def replicate(root: Path, seeds: list[int]) -> dict:
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("Training seeds must be nonempty and unique")
    base = root / "frontier-eval-fresh-step20-modal-pre-rl" / "base.jsonl"
    runs = []
    for seed in seeds:
        arms = {
            "base": base,
            "full": root / f"frontier-eval-fresh-modal-full-s{seed}-60" / "adapter.jsonl",
            "audit": root / f"frontier-eval-fresh-modal-audit-s{seed}-60" / "adapter.jsonl",
        }
        quality = compare(arms)
        family_pass = {}
        for arm, path in arms.items():
            counts = {}
            for row in load_rows(path).values():
                family = row["family"]
                counts[family] = counts.get(family, 0) + outcomes(row)[1]
            family_pass[arm] = counts
        traces = {arm: analyze(root / f"frontier-rl-modal-{arm}-s{seed}-60"
                               / "trace.jsonl") for arm in ("full", "audit")}
        summaries = {arm: json.loads((root / f"frontier-rl-modal-{arm}-s{seed}-60"
                                     / "summary.json").read_text(encoding="utf-8"))
                     for arm in ("full", "audit")}
        if any(item["steps"] != 60 for item in traces.values()):
            raise ValueError(f"Training seed {seed} has an incomplete trace")
        if any(item["seed"] != seed for item in summaries.values()):
            raise ValueError(f"Training seed mismatch for {seed}")
        full_cost = traces["full"]["summed_verifier_s"]
        audit_cost = traces["audit"]["summed_verifier_s"]
        runs.append({
            "training_seed": seed,
            "base_pass": quality["arms"]["base"]["correct_and_faster"],
            "full_pass": quality["arms"]["full"]["correct_and_faster"],
            "audit_pass": quality["arms"]["audit"]["correct_and_faster"],
            "full_gain": quality["pairs"]["full_minus_base"]["correct_and_faster"],
            "audit_gain": quality["pairs"]["audit_minus_base"]["correct_and_faster"],
            "audit_minus_full": quality["pairs"]["audit_minus_full"]["correct_and_faster"],
            "family_pass": family_pass,
            "verifier_seconds": {"full": full_cost, "audit": audit_cost},
            "verifier_reduction": 1 - audit_cost / full_cost,
            "training_wall_seconds": {arm: summaries[arm]["wall_s"]
                                      for arm in ("full", "audit")},
            "full_calls": {arm: traces[arm]["full_calls"] for arm in ("full", "audit")},
            "audited_outputs": traces["audit"]["audited_outputs"],
            "audited_groups": traces["audit"]["audited_groups"],
            "nonzero_advantage_groups": {arm: traces[arm]["nonzero_advantage_groups"]
                                         for arm in ("full", "audit")},
            "proxy_error_outputs": traces["audit"]["proxy_error_outputs"],
            "proxy_false_passes_in_audits": traces["audit"]["proxy_false_passes"],
            "proxy_false_fails_in_audits": traces["audit"]["proxy_false_fails"],
        })
    return {
        "training_seeds": seeds,
        "evaluation_samples_per_arm_per_training_seed": 48,
        "runs": runs,
        "mean_verifier_reduction": statistics.fmean(run["verifier_reduction"] for run in runs),
        "mean_audit_minus_full": statistics.fmean(run["audit_minus_full"]["right_minus_left"]
                                                  for run in runs),
        "interpretation": "Descriptive independent training-seed replication; three seeds do not "
                          "establish general noninferiority, and all eval cases share four templates.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(replicate(args.root, args.seeds), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
