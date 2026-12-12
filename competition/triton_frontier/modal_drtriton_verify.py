"""GPU-check a preregistered, bounded DRTriton SFT subset against Halo's gate."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
CASES = Path(os.environ["HALO_DRT_CASES"]) if modal.is_local() else Path("/workspace/drt_cases")
MANIFEST_SHA = (hashlib.sha256((CASES / "manifest.json").read_bytes()).hexdigest()
                if modal.is_local() else "")
app = modal.App("halo-drtriton-sft-preflight")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(CASES), "/workspace/drt_cases")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
                        or (path.is_file() and path.suffix != ".py")))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def verify(expected_manifest_sha256: str, source_sha: str, run_tag: str = "v2") -> dict:
    from competition.triton_gate.verifier import (  # noqa: PLC0415
        CompiledReferenceError,
        run_triton_verifier,
    )
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    manifest_file = CASES / "manifest.json"
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("DRTriton task manifest changed after selection")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not run_tag.replace("-", "").isalnum():
        raise ValueError(run_tag)
    output = Path("/mnt/checkpoints") / f"drtriton-sft-preflight-{run_tag}"
    output.mkdir(exist_ok=True)
    log_file = output / "verdicts.jsonl"
    previous = ([json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if log_file.exists() else [])
    if len(previous) > len(manifest["cases"]) or any(
        row["case"] != case["case"]
        for row, case in zip(previous, manifest["cases"], strict=False)
    ):
        raise RuntimeError("Saved preflight verdicts do not match the manifest")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with log_file.open("a", encoding="utf-8") as stream:
        for case in manifest["cases"][len(previous):]:
            directory = CASES / case["case"]
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            teacher = (directory / "teacher.py").read_text(encoding="utf-8")
            if (hashlib.sha256(reference.encode()).hexdigest() != case["reference_sha256"]
                    or hashlib.sha256(teacher.encode()).hexdigest() != case["teacher_sha256"]):
                raise RuntimeError("Case changed after selection: " + case["case"])
            try:
                verdict, elapsed = run_triton_verifier(
                    sandbox, submission=teacher,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=reference, timeout=120.0,
                    benchmark_baseline="compiled")
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "scored",
                       "verdict": verdict, "verifier_s": elapsed}
            except CompiledReferenceError as error:
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "baseline_error",
                       "error": str(error)[-1000:]}
            except Exception as error:  # preserve all 128 cases despite individual errors
                row = {"case": case["case"], "difficulty": case["difficulty"],
                       "operators": case["operators"], "status": "harness_error",
                       "error": repr(error)[-1000:]}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            previous.append(row)
            if len(previous) % 4 == 0:
                volume.commit()
    volume.commit()
    categories = Counter(row["status"] for row in previous)
    scored = [row for row in previous if row["status"] == "scored"]
    verified = [row for row in scored if row["verdict"].get("all_pass")]
    summary = {"source_sha": source_sha,
               "manifest_sha256": expected_manifest_sha256,
               "cases": len(previous), "categories": dict(categories),
               "teacher_correct": len(verified),
               "teacher_correct_and_faster_105": sum(
                   (row["verdict"].get("geom_speedup") or 0) > 1.05 for row in verified),
               "correct_by_difficulty": dict(Counter(row["difficulty"] for row in verified)),
               "verified_case_ids": [row["case"] for row in verified]}
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(run_tag: str = "v2") -> None:
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    result = verify.remote(MANIFEST_SHA, source_sha, run_tag)
    sys.stdout.write("DRT_SFT_PREFLIGHT " + json.dumps(result, sort_keys=True) + "\n")
