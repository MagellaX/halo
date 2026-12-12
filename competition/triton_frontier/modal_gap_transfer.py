"""Run the frozen confirmation on fresh outputs in three ordered steps."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier import gap_transfer as study
from competition.triton_frontier.modal_eval_rl import image, volume
from competition.triton_frontier.modal_gap_draw import sample_impl

app = modal.App("halo-gap-transfer")
DIGEST = "fac4ee8cee8dd284c82559a378a2c96db6102b2a5b986fe502e148ecdaa23668"
ROOT = Path(__file__).resolve().parent / "results/gap-transfer"


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200", cpu=4, memory=32768,
              timeout=600, max_containers=4, retries=0)
def sample(shard, rev):
    return sample_impl(shard, rev, study, DIGEST, study.SHARDS)


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


@app.local_entrypoint()
def main():
    ROOT.mkdir(exist_ok=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    jobs = [(s, sample.spawn(s, rev)) for s in range(study.SHARDS) if not (ROOT / f"draw-{s}.json").exists()]
    for s, job in jobs:
        result = job.get()
        write(ROOT / f"draw-{s}.json", result)
        sys.stdout.write(f"Draw {s} {len(result['records'])}\n")
        sys.stdout.flush()
