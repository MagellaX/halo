"""Evaluate the merged pre-RL frontier model on the frozen fresh panel on Modal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
MODEL = "merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df"
OUTPUT = "frontier-eval-fresh-step20-modal-pre-rl"
app = modal.App("halo-triton-frontier-fresh-base")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(
             str(ROOT / "competition"), "/workspace/competition",
             ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
             or (path.is_file() and path.suffix != ".py"),
         ))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=7200)
def evaluate(panel: str, model_name: str, output_name: str,
             benchmark_baseline: str, turns: int, resume: bool) -> dict:
    model = Path("/mnt/checkpoints") / model_name
    output = Path("/mnt/checkpoints") / output_name
    command = ["python3", "-m", "competition.triton_frontier.eval_checkpoint",
               "--base", str(model), "--output", str(output),
               "--panel", panel, "--temperature", "0.8", "--top-p", "0.95",
               "--benchmark-baseline", benchmark_baseline, "--turns", str(turns)]
    if resume:
        command.append("--resume")
    subprocess.run(command, cwd="/workspace", check=True)
    volume.commit()
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(panel: str = "fresh", model_name: str = MODEL, output_name: str = "",
         benchmark_baseline: str = "eager", turns: int = 1, resume: bool = False) -> None:
    if panel not in {"fresh", "novel"}:
        raise ValueError(panel)
    if benchmark_baseline not in {"eager", "compiled"} or not 1 <= turns <= 8:
        raise ValueError("Unsupported verifier baseline or turn count")
    if not output_name:
        output_name = OUTPUT if panel == "fresh" else "frontier-eval-novel-step20-modal-pre-rl"
    if any(not value or "/" in value or "\\" in value for value in (model_name, output_name)):
        raise ValueError("Model and output names must be single folders")
    result = evaluate.remote(panel, model_name, output_name, benchmark_baseline, turns, resume)
    sys.stdout.write(json.dumps({"output": output_name, "gpu": "H200",
                                 "results": result["results"], "wall_s": result["wall_s"],
                                 "turns": turns, "benchmark_baseline": benchmark_baseline},
                                sort_keys=True) + "\n")
