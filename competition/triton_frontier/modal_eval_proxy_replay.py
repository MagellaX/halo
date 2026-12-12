"""Replay the CPU proxy on archived held-out GPU outputs in a Modal Volume."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
VOLUME = modal.Volume.from_name("halo-frontier-cloud", version=2)
app = modal.App("halo-triton-frontier-heldout-proxy-replay")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
for name in ("competition/__init__.py", "competition/triton_gate/__init__.py",
             "competition/triton_gate/interpreter_proxy.py",
             "competition/triton_frontier/__init__.py",
             "competition/triton_frontier/replay_eval_proxy.py"):
    image = image.add_local_file(str(ROOT / name), "/workspace/" + name)


@app.function(image=image, volumes={"/mnt/checkpoints": VOLUME}, cpu=4, memory=32768,
              timeout=1800)
def run(arm: str, seed: int, panel: str) -> dict:
    store = Path("/mnt/checkpoints")
    slug = f"frontier-eval-{panel}-modal-compiled2-{arm}-s{seed}-60"
    output = store / f"frontier-proxy-replay-preserve-cols-{panel}-compiled2-{arm}-s{seed}-60"
    subprocess.run(["python3", "-m", "competition.triton_frontier.replay_eval_proxy",
                    "--eval-dir", str(store / slug), "--output", str(output)],
                   cwd="/workspace", check=True)
    VOLUME.commit()
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(arm: str = "audit", seed: int = 731, panel: str = "stress") -> None:
    if arm not in {"proxy", "audit", "targeted", "full"} or panel not in {
        "fresh", "novel", "stress"
    } or seed < 0:
        raise ValueError((arm, panel, seed))
    sys.stdout.write(json.dumps(run.remote(arm, seed, panel), sort_keys=True) + "\n")
