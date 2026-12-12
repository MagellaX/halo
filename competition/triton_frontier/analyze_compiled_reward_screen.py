"""Compare deduplicated compiled-kernel rewards with frozen CPU proxy groups."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

from competition.audited_group_math import group_advantage

STD_FLOOR = 0.01
AUDIT_PROBABILITY = 0.25


def compiled_reward(sibling: dict) -> float:
    speedup = sibling.get("geom_vs_compiled")
    if speedup is None:
        return 0.0
    return 0.25 + 0.75 * min(1.0, max(0.0, math.log(speedup) / math.log(2.0)))


def analyze(timings: Path, proxy_path: Path) -> dict:
    screen = json.loads(timings.read_text(encoding="utf-8"))
    proxy_rows = [json.loads(line) for line in proxy_path.read_text(encoding="utf-8").splitlines()]
    proxy = {row["case"]: row for row in proxy_rows}
    if len(screen["groups"]) != 40 or len(proxy) != 40 or len(proxy_rows) != 40:
        raise ValueError("Need all 40 matched screen groups")
    group_rows = []
    speedups = []
    timing_spreads = []
    for group in screen["groups"]:
        siblings = group["siblings"]
        estimate = proxy[group["case"]]
        if len(siblings) != 4 or not estimate["session_ok"] or len(estimate["proxy_pass"]) != 4:
            raise ValueError(f"Incomplete group: {group['case']}")
        if [row["archived_full_pass"] for row in siblings] != estimate["full_pass"]:
            raise ValueError(f"Proxy replay does not match the GPU screen: {group['case']}")
        if any(row.get("error") for row in siblings):
            raise ValueError(f"Compiled rebenchmark failed: {group['case']}")
        rewards = np.asarray([compiled_reward(row) for row in siblings])
        q = np.asarray([0.25 if passed else 0.0 for passed in estimate["proxy_pass"]])
        full_advantage = group_advantage(rewards, STD_FLOOR)
        proxy_advantage = group_advantage(q, STD_FLOOR)
        unique = {row["source_sha256"]: row for row in siblings if row.get("geom_vs_compiled") is not None}
        speedups.extend(row["geom_vs_compiled"] for row in unique.values())
        for row in unique.values():
            timing_spreads.extend(max(shape["ratios"]) / min(shape["ratios"])
                                  for shape in row["shapes"])
        best_is_separated = False
        if len(unique) > 1:
            bounds = []
            for row in unique.values():
                per_repeat = [math.exp(statistics.fmean(math.log(shape["ratios"][repeat])
                                                        for shape in row["shapes"]))
                              for repeat in range(screen["timing_repeats"])]
                bounds.append((row["geom_vs_compiled"], min(per_repeat), max(per_repeat)))
            bounds.sort()
            best_is_separated = bounds[-1][1] > bounds[-2][2]
        group_rows.append({"case": group["case"], "family": group["family"],
                           "correct_outputs": sum(row["archived_full_pass"] for row in siblings),
                           "unique_correct_sources": len(unique),
                           "reward_range": float(np.ptp(rewards)),
                           "best_speed_separated_from_runner_up": best_is_separated,
                           "mean_advantage_error_sq": float(np.mean((full_advantage - proxy_advantage) ** 2)),
                           "mean_full_advantage_sq": float(np.mean(full_advantage**2))})
    mean_error = statistics.mean(row["mean_advantage_error_sq"] for row in group_rows)
    mean_full = statistics.mean(row["mean_full_advantage_sq"] for row in group_rows)
    all_correct_speed = [row for row in group_rows if row["correct_outputs"] == 4
                         and row["unique_correct_sources"] > 1 and row["reward_range"] > 0.01]
    return {"timing_artifact": str(timings), "proxy_artifact": str(proxy_path),
            "screen": screen["screen"], "panel_sha256": screen["panel_sha256"],
            "source_sha": screen["source_sha"], "gpu": screen["gpu"],
            "timing_repeats": screen["timing_repeats"], "timing_rep_ms": screen["timing_rep_ms"],
            "groups": len(group_rows), "correct_outputs": sum(row["correct_outputs"] for row in group_rows),
            "unique_correct_sources": len(speedups),
            "mixed_correctness_groups": sum(0 < row["correct_outputs"] < 4 for row in group_rows),
            "all_correct_groups": sum(row["correct_outputs"] == 4 for row in group_rows),
            "all_incorrect_groups": sum(row["correct_outputs"] == 0 for row in group_rows),
            "all_correct_speed_groups": len(all_correct_speed),
            "all_correct_speed_cases": [row["case"] for row in all_correct_speed],
            "all_correct_speed_groups_with_separated_best": sum(
                row["best_speed_separated_from_runner_up"] for row in all_correct_speed),
            "compiled_speedup_unique_min": min(speedups),
            "compiled_speedup_unique_median": statistics.median(speedups),
            "compiled_speedup_unique_max": max(speedups),
            "timing_shape_spread_median": statistics.median(timing_spreads),
            "timing_shapes_spread_over_3pct": sum(value > 1.03 for value in timing_spreads),
            "timing_shapes_total": len(timing_spreads),
            "proxy_pass_full_fail": sum(p and not f for row in proxy_rows
                                        for p, f in zip(row["proxy_pass"], row["full_pass"], strict=True)),
            "proxy_fail_full_pass": sum(f and not p for row in proxy_rows
                                        for p, f in zip(row["proxy_pass"], row["full_pass"], strict=True)),
            "mean_proxy_advantage_error_sq": mean_error,
            "expected_25pct_proxy_plus_audit_advantage_mse": 3 * mean_error,
            "expected_25pct_audit_only_advantage_mse": 3 * mean_full,
            "per_group": group_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", required=True, type=Path)
    parser.add_argument("--proxy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.timings, args.proxy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write("COMPILED_REWARD_ANALYSIS " + json.dumps({
        key: value for key, value in result.items() if key != "per_group"
    }, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
