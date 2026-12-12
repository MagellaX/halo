"""Check frozen DRTitron evaluation references before model sampling."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
CASES = Path(os.environ["HALO_DRT_EVAL"]) if modal.is_local() else Path("/workspace/drt_eval")
MANIFEST_SHA = (hashlib.sha256((CASES / "manifest.json").read_bytes()).hexdigest()
                if modal.is_local() else "")
app = modal.App("halo-drtriton-eval-preflight")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(CASES), "/workspace/drt_eval")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
                        or (path.is_file() and path.suffix != ".py")))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=3600)
def preflight(expected_manifest_sha256: str) -> dict:
    from competition.triton_gate.verifier import (  # noqa: PLC0415
        CompiledReferenceError,
        run_triton_verifier,
    )
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    manifest_file = CASES / "manifest.json"
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("Evaluation manifest changed after selection")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    output = Path("/mnt/checkpoints/drtriton-eval-preflight-v1")
    output.mkdir(exist_ok=True)
    path = output / "references.jsonl"
    previous = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if path.is_file() else [])
    if len(previous) > len(manifest["cases"]) or any(
        row["case"] != case["case"]
        for row, case in zip(previous, manifest["cases"], strict=False)
    ):
        raise RuntimeError("Saved preflight does not match frozen cases")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with path.open("a", encoding="utf-8") as stream:
        for case in manifest["cases"][len(previous):]:
            directory = CASES / case["case"]
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            if hashlib.sha256(reference.encode()).hexdigest() != case["reference_sha256"]:
                raise RuntimeError("Evaluation reference changed")
            try:
                # An intentionally invalid candidate makes the real gate run
                # its compiled-reference check, without generating a model output.
                verdict, elapsed = run_triton_verifier(
                    sandbox, submission="", task_py=(directory / "task.py").read_text(),
                    task_yml=(directory / "task.yml").read_text(),
                    reference_src=reference, timeout=120.0,
                    benchmark_baseline="compiled")
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "baseline_ready",
                       "expected_candidate_error": verdict.get("error"), "verifier_s": elapsed}
            except CompiledReferenceError as error:
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "baseline_error",
                       "error": str(error)[-1000:]}
            except Exception as error:
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "harness_error",
                       "error": repr(error)[-1000:]}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            previous.append(row)
            if len(previous) % 4 == 0:
                volume.commit()
    volume.commit()
    summary = {"manifest_sha256": expected_manifest_sha256,
               "cases": len(previous),
               "status": dict(Counter(row["status"] for row in previous)),
               "baseline_ready": [row["case"] for row in previous
                                  if row["status"] == "baseline_ready"]}
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    result = preflight.remote(MANIFEST_SHA)
    sys.stdout.write("DRT_EVAL_PREFLIGHT " + json.dumps(result, sort_keys=True) + "\n")
