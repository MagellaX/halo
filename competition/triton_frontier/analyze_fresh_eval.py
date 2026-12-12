"""Compare matched three-seed Triton evaluations without treating seeds as new tasks."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

SEEDS = {731, 732, 733}
FAST_THRESHOLD = 1.05
STRONG_SPEED_THRESHOLD = 1.5
BOOTSTRAPS = 10_000


def load_rows(path: Path) -> dict[tuple[str, int], dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    indexed = {(row["case"], row["seed"]): row for row in rows}
    if len(indexed) != len(rows) or not indexed:
        raise ValueError(f"Empty or duplicate case/seed rows in {path}")
    cases = {case for case, _ in indexed}
    if any({seed for name, seed in indexed if name == case} != SEEDS for case in cases):
        raise ValueError(f"Every case must have exactly the three frozen seeds in {path}")
    return indexed


def outcomes(row: dict) -> tuple[int, int, int]:
    verdict = row["verdict"]
    correct = bool(verdict.get("all_pass"))
    speedup = verdict.get("geom_speedup")
    fast = correct and isinstance(speedup, (int, float)) and speedup > FAST_THRESHOLD
    strong = correct and isinstance(speedup, (int, float)) and speedup > STRONG_SPEED_THRESHOLD
    return int(correct), int(fast), int(strong)


def interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered))]]


def compare(arms: dict[str, Path]) -> dict:
    if len(arms) < 2:
        raise ValueError("At least two arms are needed")
    data = {name: load_rows(path) for name, path in arms.items()}
    first = next(iter(data.values()))
    keys = set(first)
    if any(set(rows) != keys for rows in data.values()):
        raise ValueError("Arms do not cover identical case/seed pairs")
    for key in keys:
        metadata = {(row[key]["prompt_sha256"], row[key]["family"],
                     row[key]["verdict"].get("benchmark_baseline"))
                    for row in data.values()}
        if len(metadata) != 1:
            raise ValueError(f"Prompt, family or benchmark baseline mismatch for {key}")
    cases = sorted({case for case, _ in keys})
    baseline = next(iter(first.values()))["verdict"].get("benchmark_baseline")
    if any(row["verdict"].get("benchmark_baseline") != baseline
           for rows in data.values() for row in rows.values()):
        raise ValueError("Mixed benchmark baselines within an arm")
    rng = random.Random(731)
    families = {key: first[key]["family"] for key in keys}
    draws = [[rng.choice(cases) for _ in cases] for _ in range(BOOTSTRAPS)]
    result = {"cases": len(cases), "seeds": sorted(SEEDS),
              "samples_per_arm": len(keys), "fast_threshold": FAST_THRESHOLD,
              "strong_speed_threshold": STRONG_SPEED_THRESHOLD,
              "benchmark_baseline": baseline,
              "bootstrap_unit": "case_with_all_three_seeds", "arms": {}, "pairs": {}}
    for name, rows in data.items():
        score = {key: outcomes(row) for key, row in rows.items()}
        result["arms"][name] = {
            "correct": sum(item[0] for item in score.values()),
            "correct_and_faster": sum(item[1] for item in score.values()),
            "correct_and_strongly_faster": sum(item[2] for item in score.values()),
            "median_correct_speedup": statistics.median(
                row["verdict"]["geom_speedup"] for row in rows.values()
                if row["verdict"].get("all_pass")
            ) if any(row["verdict"].get("all_pass") for row in rows.values()) else None,
            "per_seed": {str(seed): {
                "correct": sum(score[case, seed][0] for case in cases),
                "correct_and_faster": sum(score[case, seed][1] for case in cases),
                "correct_and_strongly_faster": sum(score[case, seed][2] for case in cases),
            } for seed in sorted(SEEDS)},
            "per_family": {family: {
                "samples": sum(label == family for label in families.values()),
                "correct": sum(score[key][0] for key, label in families.items() if label == family),
                "correct_and_faster": sum(score[key][1] for key, label in families.items()
                                          if label == family),
                "correct_and_strongly_faster": sum(score[key][2] for key, label in families.items()
                                                   if label == family),
            } for family in sorted(set(families.values()))},
        }
    names = list(data)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            left = {key: outcomes(row) for key, row in data[left_name].items()}
            right = {key: outcomes(row) for key, row in data[right_name].items()}
            pair = {}
            for index, metric in enumerate(("correct", "correct_and_faster",
                                            "correct_and_strongly_faster")):
                differences = {case: sum(right[case, seed][index] - left[case, seed][index]
                                         for seed in SEEDS) for case in cases}
                sampled = [statistics.fmean(differences[case] for case in draw) / len(SEEDS)
                           for draw in draws]
                pair[metric] = {
                    "right_minus_left": sum(differences.values()) / len(keys),
                    "case_bootstrap_95pct": interval(sampled),
                    "right_only": sum(right[key][index] > left[key][index] for key in keys),
                    "left_only": sum(left[key][index] > right[key][index] for key in keys),
                }
            both_correct = [key for key in keys if left[key][0] and right[key][0]]
            log_ratios = {key: math.log(data[right_name][key]["verdict"]["geom_speedup"] /
                                        data[left_name][key]["verdict"]["geom_speedup"])
                          for key in both_correct}
            sampled_ratios = []
            for draw in draws:
                values = [log_ratios[case, seed] for case in draw for seed in SEEDS
                          if (case, seed) in log_ratios]
                if values:
                    sampled_ratios.append(math.exp(statistics.fmean(values)))
            pair["both_correct_speed_ratio"] = {
                "samples": len(both_correct),
                "right_over_left_geomean": math.exp(statistics.fmean(log_ratios.values()))
                if log_ratios else None,
                "case_bootstrap_95pct": interval(sampled_ratios) if sampled_ratios else None,
            }
            result["pairs"][f"{right_name}_minus_{left_name}"] = pair
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", metavar=("NAME", "JSONL"), required=True)
    args = parser.parse_args()
    arms = {name: Path(path) for name, path in args.arm}
    if len(arms) != len(args.arm):
        parser.error("Arm names must be unique")
    sys.stdout.write(json.dumps(compare(arms), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
