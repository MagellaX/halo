"""Summarize saved specialist generations without collapsing failure stages."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def summarize(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len({(row["task_id"], row["seed"], row["turn"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate task/seed/turn in specialist trace")
    errors = Counter()
    source_rejected = 0
    launched = 0
    partial = 0
    correct = 0
    fast = 0
    fast_tasks = set()
    for row in rows:
        verdict = row["verdict"]
        error = verdict.get("error")
        if error:
            source_rejected += 1
            errors[error.split(" (<unknown>", 1)[0][:120]] += 1
        elif verdict.get("n_pass", 0) < verdict.get("n_tests", 0):
            errors["wrong_or_runtime"] += 1
        launched += verdict.get("triton_launches", 0) > 0
        partial += 0 < verdict.get("n_pass", 0) < verdict.get("n_tests", 0)
        if verdict.get("all_pass"):
            correct += 1
            if (verdict.get("geom_speedup") or 0.0) > 1.05:
                fast += 1
                fast_tasks.add(row["task_id"])
    return {
        "rows": len(rows),
        "distinct_tasks": len({row["task_id"] for row in rows}),
        "assistant_turn_ended": sum(bool(row.get("assistant_turn_ended")) for row in rows),
        "hit_generation_limit": sum(row["generated_tokens"] >= row["generation_limit"]
                                    for row in rows),
        "source_rejected": source_rejected,
        "triton_launched": launched,
        "partial_test_pass": partial,
        "all_tests_passed": correct,
        "correct_and_faster_than_1p05_compiled": fast,
        "fast_distinct_tasks": len(fast_tasks),
        "fast_task_ids": sorted(fast_tasks),
        "error_categories": dict(sorted(errors.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(summarize(args.trace), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
