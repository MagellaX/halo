"""Project audit variance from the frozen screen, before training the targeted arm."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

UNIFORM_P = 0.25
ALL_PROXY_PASS_P = 0.70
OTHER_P = 0.10


def analyze(path: Path) -> dict:
    screen = json.loads(path.read_text(encoding="utf-8"))
    if screen["proxy_pass_full_fail"] or screen["proxy_fail_full_pass"]:
        raise ValueError("This projection requires the observed frozen proxy labels to match")
    rows = [row for row in screen["per_group"] if 0 < row["correct_outputs"] < 4 or (
        row["correct_outputs"] == 4 and row["unique_correct_sources"] > 1
        and row["reward_range"] > 0.01
    )]
    if len(rows) != 31 or sum(row["correct_outputs"] == 4 for row in rows) != 5:
        raise ValueError("Frozen selected screen has changed")
    targeted_p = [ALL_PROXY_PASS_P if row["correct_outputs"] == 4 else OTHER_P
                  for row in rows]
    uniform_error = sum((1 / UNIFORM_P - 1) * row["mean_advantage_error_sq"]
                        for row in rows) / len(rows)
    targeted_error = sum((1 / p - 1) * row["mean_advantage_error_sq"]
                         for row, p in zip(rows, targeted_p, strict=True)) / len(rows)
    return {"source": str(path), "screen_sha": screen["panel_sha256"],
            "projection_only": True, "selected_groups": len(rows),
            "all_proxy_pass_groups": 5, "other_groups": 26,
            "uniform_probability": UNIFORM_P,
            "targeted_all_proxy_pass_probability": ALL_PROXY_PASS_P,
            "targeted_other_probability": OTHER_P,
            "uniform_expected_audits": len(rows) * UNIFORM_P,
            "targeted_expected_audits": sum(targeted_p),
            "uniform_expected_advantage_mse": uniform_error,
            "targeted_expected_advantage_mse": targeted_error,
            "assumptions": "fixed frozen groups, correct inclusion probabilities, no training response"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.analysis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
