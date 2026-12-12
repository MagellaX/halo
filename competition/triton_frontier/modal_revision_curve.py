"""Measure strict GPU pass rates at turns one, three and six of saved trajectories."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier.modal_eval_rl import image, volume

app = modal.App("halo-triton-frontier-revision-curve")


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def measure_arm(arm: str, panel: str, seed: int, steps: int, turns: int) -> dict:
    if arm not in {"base", "full", "audit"} or panel not in {"fresh", "novel"} or turns != 6:
        raise ValueError("Revision curve requires a saved six-turn base, full or audit evaluation")
    store = Path("/mnt/checkpoints")
    prefix = f"{panel}-modal-compiled2-{arm}-s{seed}-{steps}-t{turns}"
    source = store / f"frontier-eval-{prefix}"
    output = store / f"frontier-curve-{prefix}"
    if not (source / "summary.json").is_file():
        raise FileNotFoundError(source / "summary.json")
    subprocess.run(["python3", "-m", "competition.triton_frontier.eval_revision_curve",
                    "--eval-dir", str(source), "--output", str(output)],
                   cwd="/workspace", check=True)
    volume.commit()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return {"arm": arm, "panel": panel, "output": str(output),
            "full_calls": summary["full_calls_made"],
            "correct_and_faster": {turn: row["correct_and_faster"]
                                   for turn, row in summary["scores"]["arms"].items()}}


@app.local_entrypoint()
def main(panel: str = "fresh", arms: str = "base,full,audit", seed: int = 735,
         base_seed: int = 734, steps: int = 60, turns: int = 6) -> None:
    selected = tuple(arms.split(","))
    if not selected or len(set(selected)) != len(selected) or any(
        arm not in {"base", "full", "audit"} for arm in selected
    ):
        raise ValueError(arms)
    calls = {arm: measure_arm.spawn(arm, panel, base_seed if arm == "base" else seed, steps, turns)
             for arm in selected}
    for call in calls.values():
        sys.stdout.write("FRONTIER_MODAL_CURVE_DONE " + json.dumps(call.get(), sort_keys=True) + "\n")
