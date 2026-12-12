"""Verify generated external kernels on H200 with eight input variants."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
CASES = Path(os.environ["HALO_KBV_CASES"]) if modal.is_local() else Path("/workspace/external_cases")
EXPECTED = hashlib.sha256((ROOT / "competition/triton_frontier/external_kernelbench_manifest.json")
                          .read_bytes()).hexdigest() if modal.is_local() else ""
app = modal.App("halo-kernelbench-transfer-verify")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(CASES), "/workspace/external_cases")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"results", "__pycache__"})
                        or (path.is_file() and path.suffix != ".py")))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=4 * 3600)
def verify(variant: str, source_sha: str, expected_manifest_sha256: str) -> dict:
    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_gate.verifier import (  # noqa: PLC0415
        CompiledReferenceError,
        run_triton_verifier,
    )
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    if variant not in {"base", "audit"}:
        raise ValueError(variant)
    manifest_path = CASES / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("External task manifest changed after preregistration")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = Path("/mnt/checkpoints/external-kbv1") / variant
    generated = output / "generations.jsonl"
    if not generated.is_file():
        raise FileNotFoundError(generated)
    generations = [json.loads(line) for line in generated.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    if len(generations) != len(manifest["cases"]) or any(
        row["problem_id"] != case["problem_id"] or row["prompt_sha256"] != case["prompt_sha256"]
        for row, case in zip(generations, manifest["cases"], strict=True)
    ):
        raise RuntimeError("Generation coverage does not match the task manifest")
    verdict_file = output / "verdicts.jsonl"
    existing = ([json.loads(line) for line in verdict_file.read_text(encoding="utf-8").splitlines()
                 if line.strip()] if verdict_file.is_file() else [])
    if len(existing) > len(generations) or any(
        row["problem_id"] != case["problem_id"]
        for row, case in zip(existing, manifest["cases"], strict=False)
    ):
        raise RuntimeError("Saved verdicts do not match the task manifest")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    with verdict_file.open("a", encoding="utf-8") as stream:
        for generation, case in zip(generations[len(existing):],
                                    manifest["cases"][len(existing):], strict=True):
            pid = case["problem_id"]
            directory = CASES / f"{pid:03d}"
            reference = (directory / "reference.py").read_text(encoding="utf-8")
            if hashlib.sha256(reference.encode("utf-8")).hexdigest() != case["reference_sha256"]:
                raise RuntimeError(f"Reference changed for problem {pid}")
            source = extract_kernel_source(generation["completion"])
            if not source.strip():
                result = {"status": "invalid_output", "verdict": None, "verifier_s": 0.0}
            else:
                try:
                    verdict, elapsed = run_triton_verifier(
                        sandbox, submission=source,
                        task_py=(directory / "task.py").read_text(encoding="utf-8"),
                        task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                        reference_src=reference, timeout=180.0,
                        benchmark_baseline="compiled")
                    result = {"status": "scored", "verdict": verdict, "verifier_s": elapsed}
                except CompiledReferenceError as error:
                    result = {"status": "baseline_error", "verdict": None,
                              "error": str(error)[-1000:], "verifier_s": None}
                except Exception as error:  # preserve progress; these are infrastructure errors
                    result = {"status": "harness_error", "verdict": None,
                              "error": repr(error)[-1000:], "verifier_s": None}
            row = {"variant": variant, "problem_id": pid, "name": case["name"],
                   "prompt_sha256": case["prompt_sha256"],
                   "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                   "generated_tokens": generation["generated_tokens"], **result}
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            if (len(existing) + 1) % 3 == 0:
                volume.commit()
            existing.append(row)
    volume.commit()
    valid = [row for row in existing if row["status"] == "scored"]
    summary = {"variant": variant, "source_sha": source_sha,
               "task_manifest_sha256": expected_manifest_sha256,
               "tasks": len(existing), "scored": len(valid),
               "baseline_errors": sum(row["status"] == "baseline_error" for row in existing),
               "harness_errors": sum(row["status"] == "harness_error" for row in existing),
               "correct": sum(bool(row["verdict"].get("all_pass")) for row in valid),
               "correct_and_faster_105": sum(
                   bool(row["verdict"].get("all_pass"))
                   and (row["verdict"].get("geom_speedup") or 0) > 1.05 for row in valid)}
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8")
    volume.commit()
    return summary


@app.local_entrypoint()
def main(variant: str = "audit") -> None:
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    result = verify.remote(variant, source_sha, EXPECTED)
    sys.stdout.write("KBV_EXTERNAL_VERIFIED " + json.dumps(result, sort_keys=True) + "\n")
