"""Compare six-turn audited RL with matched full-verifier RL and an untrained base."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyze_fresh_eval import compare
from .analyze_rl_trace import analyze as analyze_trace

ARMS = ("full", "audit")
PANELS = ("fresh", "stress", "novel")


def revision_summary(path: Path, turns: int) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    counts = [{"passed": 0, "failed": 0, "unknown": 0} for _ in range(turns - 1)]
    trajectories = {"proxy_ever_passed": 0, "proxy_failed_then_passed": 0,
                    "proxy_passed_then_failed": 0, "final_full_passed": 0,
                    "final_full_passed_after_proxy_failure": 0,
                    "final_full_failed_after_proxy_pass": 0}
    for row in rows:
        if row.get("turns") != turns or len(row.get("revisions", [])) != turns - 1:
            raise ValueError(f"Incomplete revision trajectory in {path}")
        outcomes = []
        for index, revision in enumerate(row["revisions"]):
            proxy = revision["proxy"]
            outcome = ("unknown" if not proxy["session_ok"] or proxy["results"][0]["passed"] is None
                       else "passed" if proxy["results"][0]["passed"] else "failed")
            counts[index][outcome] += 1
            outcomes.append(outcome)
        final_passed = bool(row["verdict"].get("all_pass"))
        trajectories["proxy_ever_passed"] += "passed" in outcomes
        trajectories["proxy_failed_then_passed"] += any(
            previous == "failed" and "passed" in outcomes[index + 1:]
            for index, previous in enumerate(outcomes)
        )
        trajectories["proxy_passed_then_failed"] += any(
            previous == "passed" and "failed" in outcomes[index + 1:]
            for index, previous in enumerate(outcomes)
        )
        trajectories["final_full_passed"] += final_passed
        trajectories["final_full_passed_after_proxy_failure"] += final_passed and "failed" in outcomes
        trajectories["final_full_failed_after_proxy_pass"] += not final_passed and "passed" in outcomes
    return {"trajectories": len(rows), "turns": counts, "trajectory_patterns": trajectories}


def analyze(results: Path, seed: int, steps: int, turns: int,
            panels: tuple[str, ...] = PANELS, base_seed: int | None = None) -> dict:
    base_seed = seed if base_seed is None else base_seed
    training = {}
    for arm in ARMS:
        directory = results / f"frontier-rl-modal-compiled2-{arm}-s{seed}-{steps}-t{turns}"
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        trace = analyze_trace(directory / "trace.jsonl")
        if (summary["arm"], summary["steps"], summary["turns"], manifest["turns"],
            trace["steps"]) != (arm, steps, turns, turns, steps):
            raise ValueError(f"Training artifact mismatch for {arm}")
        training[arm] = {"wall_s": summary["wall_s"], "source_sha": manifest["source_sha"],
                         **trace}
    training["audit"]["full_call_reduction_vs_full"] = (
        1 - training["audit"]["full_calls"] / training["full"]["full_calls"]
    )
    training["audit"]["wall_reduction_vs_full"] = (
        1 - training["audit"]["wall_s"] / training["full"]["wall_s"]
    )
    training["audit"]["summed_verifier_s_reduction_vs_full"] = (
        1 - training["audit"]["summed_verifier_s"] / training["full"]["summed_verifier_s"]
    )
    evaluations = {}
    for panel in panels:
        paths = {arm: results / f"frontier-eval-{panel}-modal-compiled2-{arm}-s{seed}-{steps}-t{turns}"
                 / "adapter.jsonl" for arm in ARMS}
        paths["base"] = (results / f"frontier-eval-{panel}-modal-compiled2-base-s{base_seed}-{steps}-t{turns}"
                         / "base.jsonl")
        evaluations[panel] = {"scores": compare(paths),
                              "revisions": {name: revision_summary(path, turns)
                                            for name, path in paths.items()}}
    return {"seed": seed, "base_eval_seed": base_seed, "steps": steps,
            "turns": turns, "panels": list(panels),
            "training": training,
            "evaluations": evaluations,
            "note": "One training seed; evaluation draws on each case are correlated."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=734)
    parser.add_argument("--base-seed", type=int)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--panels", default=",".join(PANELS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panels = tuple(args.panels.split(","))
    if not panels or len(set(panels)) != len(panels) or any(panel not in PANELS for panel in panels):
        parser.error("panels must be a unique subset of fresh,stress,novel")
    result = analyze(args.results, args.seed, args.steps, args.turns, panels, args.base_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"output": str(args.output), "seed": args.seed,
                                 "training_full_calls": {arm: row["full_calls"]
                                                         for arm, row in result["training"].items()},
                                 "correct": {panel: {arm: row["correct"]
                                                     for arm, row in result["evaluations"][panel]["scores"]["arms"].items()}
                                             for panel in panels}}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
