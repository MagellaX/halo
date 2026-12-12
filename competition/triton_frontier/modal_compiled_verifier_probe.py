"""Check the compiled-reference verifier on an archived correct kernel."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
SCREEN = "frontier-frontier-sft-step20-1d0d93bf3712-step20-t0p8-p0p95-screen-542fd61b8b2d"
CASE = "norm_s1p0_sigmoid_r0p0"
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
app = modal.App("halo-triton-compiled-verifier-probe")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).add_local_dir(
    str(ROOT / "competition"), "/workspace/competition",
    ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
    or (path.is_file() and path.suffix != ".py"),
)


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=900)
def probe() -> dict:
    from competition.triton_gate.verifier import run_triton_verifier  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    screen = Path("/mnt/checkpoints") / SCREEN
    row = next(row for row in (json.loads(line) for line in (screen / "records.jsonl").open(
        encoding="utf-8"
    )) if row["case"] == CASE)
    sibling = next(s for s in row["siblings"] if s["verdict"].get("all_pass"))
    directory = screen / "panel" / CASE
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verdict, elapsed = run_triton_verifier(
        sandbox, submission=sibling["source"],
        task_py=(directory / "task.py").read_text(encoding="utf-8"),
        task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
        reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
        timeout=240.0, benchmark_baseline="compiled",
    )
    return {"case": CASE, "source_sha256": sibling["source_sha256"],
            "verdict": verdict, "verifier_s": elapsed}


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write("COMPILED_VERIFIER_PROBE " + json.dumps(probe.remote(), sort_keys=True) + "\n")
