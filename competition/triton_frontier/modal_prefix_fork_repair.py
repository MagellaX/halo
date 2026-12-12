"""Bounded cloud test of generic versus numeric CPU feedback for kernel repair."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier.modal_eval_rl import image, volume

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
app = modal.App("halo-triton-frontier-prefix-fork-repair")


@app.function(image=image, volumes={"/mnt/checkpoints": volume},
              gpu="H200", cpu=4, memory=32768, timeout=4000)
def measure(source_sha: str) -> dict:
    from competition.triton_frontier.prefix_fork_repair import run  # noqa: PLC0415

    output = Path("/mnt/checkpoints/frontier-repair-fork-audit-s735-h200-v1")
    summary = run(Path("/mnt/checkpoints"), output, volume)
    summary["source_sha"] = source_sha
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    sys.stdout.write("FRONTIER_REPAIR_DONE " + json.dumps(measure.remote(source_sha),
                                                      sort_keys=True) + "\n")
