"""Replay a frozen GPU rollout screen with the CPU proxy on Modal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
SCREEN = "frontier-frontier-sft-step20-1d0d93bf3712-step20-t0p8-p0p95-screen-542fd61b8b2d"
OUTPUT = SCREEN + "-modal-proxy-v2"
VOLUME = modal.Volume.from_name("halo-frontier-cloud", version=2)
app = modal.App("halo-triton-frontier-proxy-replay")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
for name in (
    "competition/__init__.py",
    "competition/audited_group_math.py",
    "competition/triton_curriculum/__init__.py",
    "competition/triton_curriculum/proxy_screen.py",
    "competition/triton_gate/__init__.py",
    "competition/triton_gate/interpreter_proxy.py",
):
    image = image.add_local_file(str(ROOT / name), "/workspace/" + name)


@app.function(image=image, volumes={"/mnt/checkpoints": VOLUME}, cpu=4, memory=32768,
              timeout=1200)
def replay() -> dict:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    source = Path("/mnt/checkpoints") / SCREEN
    target = Path("/mnt/checkpoints") / OUTPUT
    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace"
    subprocess.run(["python3", "-m", "competition.triton_curriculum.proxy_screen",
                    "--screen", str(source), "--output", str(target)],
                   cwd="/workspace", env=env, check=True)
    VOLUME.commit()
    return json.loads((target / "summary.json").read_text())


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(replay.remote(), sort_keys=True) + "\n")
