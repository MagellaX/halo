"""Evaluate the pinned untouched Qwen3-4B model on the frozen GPU panel."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
REPO = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL = "qwen3-4b-instruct-2507-cdbee75"
app = modal.App("halo-triton-frontier-original-base-eval")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([]).add_local_dir(
             str(ROOT / "competition"), "/workspace/competition",
             ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
             or (path.is_file() and path.suffix != ".py"),
         ))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=3600)
def evaluate(panel: str) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    store = Path("/mnt/checkpoints")
    model = store / MODEL
    snapshot_download(repo_id=REPO, revision=REVISION, local_dir=model)
    volume.commit()
    output = store / f"frontier-eval-{panel}-modal-original-base"
    subprocess.run(
        ["python3", "-m", "competition.triton_frontier.eval_checkpoint",
         "--base", str(model), "--output", str(output), "--panel", panel,
         "--temperature", "0.8", "--top-p", "0.95"],
        cwd="/workspace", check=True,
    )
    volume.commit()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return {"model": REPO, "revision": REVISION, "output": str(output),
            "result": summary["results"]["base"], "wall_s": summary["wall_s"]}


@app.local_entrypoint()
def main(panel: str = "fresh") -> None:
    if panel not in {"fresh", "novel"}:
        raise ValueError(panel)
    sys.stdout.write("FRONTIER_ORIGINAL_BASE_EVAL " + json.dumps(
        evaluate.remote(panel), sort_keys=True) + "\n")
