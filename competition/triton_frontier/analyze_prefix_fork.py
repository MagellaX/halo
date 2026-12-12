"""Summarize matched strict GPU outcomes of a prefix-fork repair test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(rows: list[dict]) -> dict:
    counts = {mode: {"turn4_correct_and_faster": 0, "turn8_correct_and_faster": 0,
                     "turn4_correct": 0, "turn8_correct": 0,
                     "best_checked_correct_and_faster": 0,
                     "turn4_success_lost_by_turn8": 0,
                     "turn8_recovery_after_turn4": 0,
                     "changed_transitions": 0, "proxy_s": 0.0, "strict_s": 0.0}
              for mode in ("current", "detailed")}
    pairs = {"turn4_detailed_only": 0, "turn4_current_only": 0,
             "turn8_detailed_only": 0, "turn8_current_only": 0}
    first_correct_and_faster = 0
    for row in rows:
        first_correct_and_faster += bool(row["turn1_strict"]["correct_and_faster"])
        arm_scores = {}
        for mode, arm in row["arms"].items():
            item = counts[mode]
            item["changed_transitions"] += arm["changed_transitions"]
            item["proxy_s"] += sum(float(step["proxy"]["wall_s"])
                                   for step in arm["history"][1:] if "proxy" in step)
            item["strict_s"] += sum(float(step["strict"]["verifier_s"])
                                    for step in arm["history"] if "strict" in step)
            arm_scores[mode] = {}
            for turn in (4, 8):
                strict = next(step["strict"] for step in arm["history"] if step["turn"] == turn)
                good = bool(strict["correct_and_faster"])
                arm_scores[mode][turn] = good
                item[f"turn{turn}_correct_and_faster"] += good
                item[f"turn{turn}_correct"] += bool(strict["verdict"]["all_pass"])
            fourth, eighth = arm_scores[mode][4], arm_scores[mode][8]
            item["best_checked_correct_and_faster"] += fourth or eighth
            item["turn4_success_lost_by_turn8"] += fourth and not eighth
            item["turn8_recovery_after_turn4"] += eighth and not fourth
        for turn in (4, 8):
            a, b = arm_scores["current"][turn], arm_scores["detailed"][turn]
            pairs[f"turn{turn}_detailed_only"] += b and not a
            pairs[f"turn{turn}_current_only"] += a and not b
    for mode in counts:
        for key in ("proxy_s", "strict_s"):
            counts[mode][key] = round(counts[mode][key], 3)
    return {"completed_pairs": len(rows), "turn1_correct_and_faster": first_correct_and_faster,
            "arms": counts, "pairs": pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError("No completed pairs")
    result = summarize(rows)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
