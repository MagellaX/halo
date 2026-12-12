"""Check the public one-command evaluator against a merged cloud checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

from competition.triton_frontier.modal_eval_rl import image, volume

app = modal.App("halo-triton-frontier-public-eval-check")
SLUG = "frontier-rl-modal-compiled2-audit-s731-60"
ORIGINAL = "qwen3-4b-instruct-2507-cdbee75"


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=3600)
def check(model_variant: str) -> dict:
    if model_variant not in {"trained", "original"}:
        raise ValueError(model_variant)
    store = Path("/mnt/checkpoints")
    model = store / (f"{SLUG}-merged" if model_variant == "trained" else ORIGINAL)
    output = store / f"frontier-eval-public-{model.name}"
    required = "halo_package_manifest.json" if model_variant == "trained" else "config.json"
    if not (model / required).is_file():
        raise FileNotFoundError(model)
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(["python3", "-m", "competition.triton_frontier.eval_public",
                    "--model", str(model), "--panel", "fresh", "--turns", "1",
                    "--benchmark-baseline", "compiled", "--output", str(output)],
                   cwd="/workspace", check=True)
    volume.commit()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return {"model_variant": model_variant, "output": str(output),
            "wall_s": summary["wall_s"],
            "turns": summary["turns"],
            "benchmark_baseline": summary["benchmark_baseline"],
            "per_seed": summary["results"]["base"]["per_seed"]}


@app.local_entrypoint()
def main(model_variant: str = "trained") -> None:
    sys.stdout.write("PUBLIC_EVAL_CHECK " + json.dumps(check.remote(model_variant), sort_keys=True) + "\n")
