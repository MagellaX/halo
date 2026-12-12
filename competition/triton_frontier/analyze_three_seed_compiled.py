"""Summarize the matched one-turn compiled-reward replication across training seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze_fresh_eval import compare
from .analyze_rl_trace import analyze as analyze_trace

SEEDS = (731, 732, 733)
ARMS = ("audit", "full")
PANELS = ("fresh", "stress", "novel")


def analyze(results: Path) -> dict:
    runs = {}
    for seed in SEEDS:
        training = {}
        for arm in ARMS:
            directory = results / f"frontier-rl-modal-compiled2-{arm}-s{seed}-60"
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            trace = analyze_trace(directory / "trace.jsonl")
            if (summary["arm"], summary["seed"], trace["steps"]) != (arm, seed, 60):
                raise ValueError(f"Training mismatch for {seed}/{arm}")
            training[arm] = {"wall_s": summary["wall_s"], **trace}
        evaluations = {}
        for panel in PANELS:
            paths = {
                "base": results / f"frontier-eval-{panel}-modal-compiled2-base-s731-60/base.jsonl",
                **{arm: results / f"frontier-eval-{panel}-modal-compiled2-{arm}-s{seed}-60"
                   / "adapter.jsonl" for arm in ARMS},
            }
            scores = compare(paths)
            if scores["benchmark_baseline"] != "compiled":
                raise ValueError(f"Wrong benchmark baseline for {seed}/{panel}")
            evaluations[panel] = {
                "samples_per_arm": scores["samples_per_arm"],
                "arms": {arm: {key: scores["arms"][arm][key]
                                for key in ("correct", "correct_and_faster",
                                            "correct_and_strongly_faster")}
                         for arm in paths},
                "audit_minus_full": {
                    metric: scores["arms"]["audit"][metric] - scores["arms"]["full"][metric]
                    for metric in ("correct", "correct_and_faster", "correct_and_strongly_faster")
                },
            }
        runs[str(seed)] = {"training": training, "evaluations": evaluations}
    totals = {arm: {
        key: sum(runs[str(seed)]["training"][arm][key] for seed in SEEDS)
        for key in ("full_calls", "wall_s", "summed_verifier_s")
    } for arm in ARMS}
    totals["audit"]["full_call_reduction"] = 1 - totals["audit"]["full_calls"] / totals["full"]["full_calls"]
    totals["audit"]["wall_reduction"] = 1 - totals["audit"]["wall_s"] / totals["full"]["wall_s"]
    totals["audit"]["verifier_time_reduction"] = (
        1 - totals["audit"]["summed_verifier_s"] / totals["full"]["summed_verifier_s"]
    )
    return {"training_seeds": list(SEEDS), "base_eval_reused": True,
            "evaluation_draws_per_case": 3, "runs": runs, "totals": totals,
            "limits": "Three training seeds on four synthetic train families; draws and reused base are not independent tasks."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.results)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"output": str(args.output), "totals": result["totals"],
                                 "correct_and_faster": {
                                     panel: {str(seed): {
                                         arm: result["runs"][str(seed)]["evaluations"][panel]["arms"][arm]["correct_and_faster"]
                                         for arm in ("base", *ARMS)} for seed in SEEDS}
                                     for panel in PANELS}}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
