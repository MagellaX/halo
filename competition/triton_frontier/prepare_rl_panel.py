"""Freeze RL prompts only where sampled outputs show a real learning frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from competition.triton_frontier.analyze_compiled_reward_screen import compiled_reward
from competition.triton_frontier.panel import build_panel

PANEL_SHA256 = "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b"
FROZEN_ROWS_SHA256 = "bad2cae7830ae87298301449ea4bc65cf2957e4c428edbc58a9c0713d506dcbc"
MIN_MIXED = 8
MIN_SELECTED = 16
SPEED_GAP = 0.15  # Exceeds twice the observed v2 same-source speedup range (max 0.056).
REWARD_GAP = 0.01  # A raw speed gap has no gradient when both rewards hit the 4x cap.


def prepare(screen: Path, output: Path, compiled_screen: Path | None = None) -> dict:
    summary = json.loads((screen / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (screen / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    if (summary.get("panel"), summary.get("panel_sha256"), summary.get("groups")) != (
        "frontier", PANEL_SHA256, 40
    ) or len(records) != 40:
        raise RuntimeError("Need the complete frozen frontier screen")
    compiled_by_case = None
    if compiled_screen is not None:
        compiled = json.loads(compiled_screen.read_text(encoding="utf-8"))
        if (compiled.get("screen"), compiled.get("panel_sha256"), len(compiled.get("groups", []))) != (
            screen.name, PANEL_SHA256, 40
        ):
            raise RuntimeError("Compiled reward screen differs from the frozen rollout screen")
        compiled_by_case = {group["case"]: group for group in compiled["groups"]}
        if len(compiled_by_case) != 40:
            raise RuntimeError("Compiled reward screen has duplicate cases")
    output.mkdir(parents=True, exist_ok=False)
    panel = build_panel(output / "panel")
    if (output / "panel" / "panel.sha256").read_text().strip() != PANEL_SHA256:
        raise RuntimeError("Frontier program manifest changed")
    by_case = {case["case"]: case for case in panel if case["split"] == "train"}
    if {row["case"] for row in records} != set(by_case):
        raise RuntimeError("Frontier screen does not cover exactly the 40 training programs")
    selected = []
    for row in records:
        siblings = row["siblings"]
        if len(siblings) != 4 or any(s["verdict"].get("gate") != "triton-v2-cudagraph" for s in siblings):
            raise RuntimeError("Need four v2 GPU verdicts for every training program")
        unique = len({s["source_sha256"] for s in siblings})
        correct = sum(bool(s["verdict"].get("all_pass")) for s in siblings)
        mixed = unique > 1 and 0 < correct < 4
        speeds = [s["verdict"].get("geom_speedup") for s in siblings]
        rewards = [s["reward"] for s in siblings]
        if compiled_by_case is not None:
            measured = compiled_by_case[row["case"]]["siblings"]
            if [s["source_sha256"] for s in siblings] != [s["source_sha256"] for s in measured]:
                raise RuntimeError(f"Compiled reward sources differ for {row['case']}")
            if any(bool(s["verdict"]["all_pass"]) != (m.get("geom_vs_compiled") is not None)
                   for s, m in zip(siblings, measured, strict=True)):
                raise RuntimeError(f"Compiled reward validity differs for {row['case']}")
            rewards = [compiled_reward(s) for s in measured]
            speed = unique > 1 and correct == 4 and max(rewards) - min(rewards) > REWARD_GAP
        else:
            speed = unique > 1 and correct == 4 and all(isinstance(x, (int, float)) for x in speeds) and (
                max(speeds) - min(speeds) > SPEED_GAP
            ) and max(rewards) - min(rewards) > REWARD_GAP
        if mixed or speed:
            case = by_case[row["case"]]
            prompt = (output / "panel" / case["case"] / "prompt.txt").read_text(encoding="utf-8")
            if hashlib.sha256(prompt.encode()).hexdigest() != case["prompt_sha256"]:
                raise RuntimeError("Training prompt hash mismatch")
            selected.append({"case": case["case"], "family": case["family"],
                             "split": "train", "prompt": prompt,
                             "selection": "mixed_correctness" if mixed else "speed_gap",
                             "sampled_correct": correct, "sampled_unique_sources": unique})
    mixed_count = sum(row["selection"] == "mixed_correctness" for row in selected)
    if mixed_count < MIN_MIXED or len(selected) < MIN_SELECTED:
        raise RuntimeError(f"No-go for paired RL: {mixed_count} mixed, {len(selected)} selected; "
                           f"need at least {MIN_MIXED} mixed and {MIN_SELECTED} total")
    dataset = output / "train.jsonl"
    dataset.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in selected),
                       encoding="utf-8")
    manifest = {"panel_sha256": PANEL_SHA256, "screen": str(screen),
                "compiled_screen": str(compiled_screen) if compiled_screen else None,
                "reward_objective": "compiled2" if compiled_screen else "eager4",
                "screen_base_path": summary.get("base_path"),
                "screen_adapter": summary.get("adapter"),
                "selected": len(selected), "mixed_correctness": mixed_count,
                "speed_gap": len(selected) - mixed_count,
                "families": sorted({row["family"] for row in selected}),
                "cases": [{key: value for key, value in row.items() if key != "prompt"} for row in selected]}
    (output / "selection.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def prepare_frozen(release: Path, output: Path) -> dict:
    """Restore the published 31-row compiled-reward training set without a private screen."""
    metadata = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    entry = metadata["files"]["selected_rl_prompts.jsonl"]
    if (metadata["frontier_panel_sha256"], entry["rows"], entry["sha256"]) != (
        PANEL_SHA256, 31, FROZEN_ROWS_SHA256
    ):
        raise RuntimeError("Frozen RL release manifest differs from the measured selection")
    source = (release / "selected_rl_prompts.jsonl").read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != FROZEN_ROWS_SHA256:
        raise RuntimeError("Frozen RL rows differ from the measured selection")
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    if len(rows) != 31 or len({row["case"] for row in rows}) != 31:
        raise RuntimeError("Frozen RL rows need 31 distinct training cases")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    panel = build_panel(output / "panel")
    if (output / "panel" / "panel.sha256").read_text().strip() != PANEL_SHA256:
        raise RuntimeError("Frontier program manifest changed")
    cases = {case["case"]: case for case in panel if case["split"] == "train"}
    fields = {"case", "family", "prompt", "sampled_correct", "sampled_unique_sources",
              "selection", "split"}
    for row in rows:
        case = cases.get(row["case"])
        if (set(row) != fields or case is None or row["split"] != "train"
                or row["family"] != case["family"]
                or row["selection"] not in {"mixed_correctness", "speed_gap"}
                or type(row["sampled_correct"]) is not int
                or type(row["sampled_unique_sources"]) is not int
                or not 0 <= row["sampled_correct"] <= 4
                or not 1 <= row["sampled_unique_sources"] <= 4):
            raise RuntimeError("Frozen RL row has invalid training metadata")
        prompt = (output / "panel" / row["case"] / "prompt.txt").read_text(encoding="utf-8")
        if row["prompt"] != prompt or hashlib.sha256(prompt.encode()).hexdigest() != case["prompt_sha256"]:
            raise RuntimeError(f"Frozen RL prompt differs from panel: {row['case']}")
    mixed = sum(row["selection"] == "mixed_correctness" for row in rows)
    if mixed != 26:
        raise RuntimeError("Frozen RL selection counts differ from measured run")
    (output / "train.jsonl").write_bytes(source.encode("utf-8"))
    result = {"panel_sha256": PANEL_SHA256, "screen": None, "compiled_screen": None,
              "reward_objective": "compiled2", "screen_base_path": None,
              "screen_adapter": None, "selected": len(rows), "mixed_correctness": mixed,
              "speed_gap": len(rows) - mixed,
              "families": sorted({row["family"] for row in rows}),
              "cases": [{key: value for key, value in row.items() if key != "prompt"} for row in rows]}
    (output / "selection.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--screen", type=Path)
    source.add_argument("--frozen-release", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiled-screen", type=Path)
    args = parser.parse_args()
    if args.frozen_release and args.compiled_screen:
        parser.error("--compiled-screen is used only with --screen")
    sys.stdout.write("FRONTIER_RL_SELECTION " + json.dumps(
        prepare_frozen(args.frozen_release, args.output) if args.frozen_release else
        prepare(args.screen, args.output, args.compiled_screen), sort_keys=True
    ) + "\n")


if __name__ == "__main__":
    main()
