"""Report source diversity and distinguish reward variation from timing noise."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def analyze(path: Path) -> dict:
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != summary["groups"] or any(len(row["siblings"]) != 4 for row in rows):
        raise RuntimeError("Screen records are incomplete")
    identical_ranges = []
    cases = []
    for row in rows:
        siblings = row["siblings"]
        sources = {sibling["source_sha256"] for sibling in siblings}
        correct = sum(bool(sibling["verdict"].get("all_pass")) for sibling in siblings)
        rewards = [sibling["reward"] for sibling in siblings]
        spread = max(rewards) - min(rewards)
        if len(sources) == 1:
            identical_ranges.append(spread)
        cases.append({"case": row["case"], "unique_sources": len(sources),
                      "correct": correct, "reward_range": spread})
    ordered = sorted(identical_ranges)
    return {"panel": summary.get("panel", "curriculum"), "groups": len(rows),
            "samples": 4 * len(rows), "unique_sources_total": len({
                sibling["source_sha256"] for row in rows for sibling in row["siblings"]}),
            "one_source_groups": len(identical_ranges),
            "mixed_correctness_groups": sum(0 < row["correct"] < 4 for row in cases),
            "different_source_groups": sum(row["unique_sources"] > 1 for row in cases),
            "different_source_meaningful_groups": sum(
                row["unique_sources"] > 1 and row["reward_range"] > 0.05 for row in cases),
            "identical_source_reward_range_median": (
                statistics.median(ordered) if ordered else None),
            "identical_source_reward_range_p95": (
                ordered[int(0.95 * (len(ordered) - 1))] if ordered else None),
            "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(analyze(args.screen), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
