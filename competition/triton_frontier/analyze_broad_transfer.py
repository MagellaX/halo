"""Pair frozen broad-transfer generations and report task-clustered gains."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def records(path: Path) -> dict[tuple[str, str, int], dict]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["label"], str(row["task_id"]), int(row["seed"]))
        if key in result:
            raise ValueError(f"Duplicate record: {key}")
        result[key] = row
    return result


def passed(row: dict, fast: bool) -> int:
    if row["status"] != "scored":
        return 0
    verdict = row["verdict"]
    return int(bool(verdict.get("all_pass")) and
               (not fast or (verdict.get("geom_speedup") or 0) > 1.05))


def interval(task_deltas: list[list[int]], rng: random.Random) -> list[float]:
    n = len(task_deltas)
    values = []
    for _ in range(10_000):
        sample = [task_deltas[rng.randrange(n)] for _ in range(n)]
        values.append(sum(sum(task) for task in sample) / sum(len(task) for task in sample))
    values.sort()
    return [values[250], values[9749]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warm", type=Path)
    parser.add_argument("broad", type=Path)
    parser.add_argument("--expected-tasks", type=int, default=26)
    args = parser.parse_args()
    warm = records(args.warm)
    broad = records(args.broad)
    if warm.keys() != broad.keys() or len(warm) != args.expected_tasks * 3:
        raise ValueError("Expected the same complete task x 3-seed panel")
    tasks = {key[:2] for key in warm}
    if len(tasks) != args.expected_tasks or any(
        {key[2] for key in warm if key[:2] == task} != {731, 732, 733}
        for task in tasks
    ):
        raise ValueError("Missing task or sampling seed")
    for key in warm:
        if warm[key]["prompt_sha256"] != broad[key]["prompt_sha256"]:
            raise ValueError(f"Prompt mismatch: {key}")
    out = {"n_tasks": args.expected_tasks, "n_samples": len(warm), "by_dataset": {}}
    for label in ("all", *sorted({key[0] for key in warm})):
        keys = sorted(key for key in warm if label == "all" or key[0] == label)
        group = {"n_tasks": len({key[:2] for key in keys}), "n_samples": len(keys)}
        for fast, name in ((False, "correct"), (True, "correct_faster_105")):
            before = [passed(warm[key], fast) for key in keys]
            after = [passed(broad[key], fast) for key in keys]
            by_task: dict[tuple[str, str], list[int]] = defaultdict(list)
            for key, old, new in zip(keys, before, after, strict=True):
                by_task[key[:2]].append(new - old)
            group[name] = {"warm": sum(before), "broad": sum(after),
                           "gain": sum(after) - sum(before),
                           "gain_rate_ci95_task_bootstrap": interval(
                               list(by_task.values()), random.Random(731))}
        out["by_dataset"][label] = group
    sys.stdout.write(json.dumps(out, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
