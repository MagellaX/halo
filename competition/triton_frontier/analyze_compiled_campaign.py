"""Join complete training traces and matched held-out panels for one RL seed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze_fresh_eval import compare
from .analyze_rl_trace import analyze as analyze_trace

ARMS = ("proxy", "audit", "targeted", "full")
PANELS = ("fresh", "stress", "novel")


def _speed_only_groups(path: Path) -> int:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return sum(bool(group["full"]) and all(item["verdict"].get("all_pass")
                                            for item in group["full"])
               and any(abs(value) > 1e-9 for value in group["corrected_advantage"])
               for row in rows for group in row["groups"])


def analyze(results: Path, seed: int, base_seed: int = 731) -> dict:
    training = {}
    for arm in ARMS:
        directory = results / f"frontier-rl-modal-compiled2-{arm}-s{seed}-60"
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        trace_path = directory / "trace.jsonl"
        trace = analyze_trace(trace_path)
        if (summary["arm"], summary["seed"], trace["arm"], trace["steps"],
            manifest["reward_objective"]) != (arm, seed, arm, 60, "compiled2"):
            raise ValueError(f"Training artifact mismatch for {arm}")
        training[arm] = {"wall_s": summary["wall_s"], "source_sha": manifest["source_sha"],
                         "speed_only_nonzero_groups": _speed_only_groups(trace_path), **trace}
    full_calls = training["full"]["full_calls"]
    full_wall = training["full"]["wall_s"]
    for arm in ARMS:
        training[arm]["full_call_reduction_vs_full"] = 1 - training[arm]["full_calls"] / full_calls
        training[arm]["wall_reduction_vs_full"] = 1 - training[arm]["wall_s"] / full_wall
    evaluations = {}
    for panel in PANELS:
        paths = {"base": results / f"frontier-eval-{panel}-modal-compiled2-base-s{base_seed}-60"
                 / "base.jsonl"}
        paths.update({arm: results / f"frontier-eval-{panel}-modal-compiled2-{arm}-s{seed}-60"
                      / "adapter.jsonl" for arm in ARMS})
        evaluations[panel] = compare(paths)
        if evaluations[panel]["benchmark_baseline"] != "compiled":
            raise ValueError(f"Evaluation baseline mismatch on {panel}")
    return {"training_seed": seed, "base_eval_reference_seed": base_seed,
            "training": training, "evaluations": evaluations,
            "note": "Eval draws reuse three generation seeds on each fixed case; training seed is one unit."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.results, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({
        "output": str(args.output), "seed": args.seed,
        "training": {arm: {key: row[key] for key in (
            "full_calls", "wall_s", "speed_only_nonzero_groups")}
                     for arm, row in result["training"].items()},
        "correct": {panel: {arm: row["correct"] for arm, row in summary["arms"].items()}
                    for panel, summary in result["evaluations"].items()},
    }, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
