"""Independently repeat the frozen external speed hit on a fresh H200 job."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
KBV = Path(os.environ["HALO_KBV_CASES"]) if modal.is_local() else Path("/workspace/kbv")
EVIDENCE = (ROOT / "competition/triton_frontier/results/drtriton-broad-gate/broad/fast"
            if modal.is_local() else Path("/workspace/evidence"))

app = modal.App("halo-reverify-external-hit")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .add_local_dir(str(KBV), "/workspace/kbv")
         .add_local_dir(str(EVIDENCE), "/workspace/evidence")
         .add_local_dir(str(ROOT / "competition"), "/workspace/competition",
                        ignore=lambda path: (path.is_dir() and path.name in {"__pycache__", "results"})
                        or (path.is_file() and path.suffix != ".py")))


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, gpu="H200",
              cpu=4, memory=32768, timeout=1800)
def reverify() -> dict:
    from competition.kernel_eval.upstream.kernels import extract_kernel_source  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    records = [json.loads(line) for line in (EVIDENCE / "generations.jsonl").read_text().splitlines()]
    verdicts = [json.loads(line) for line in (EVIDENCE / "verdicts.jsonl").read_text().splitlines()]
    key = ("kbv", 12, 731)
    generation = next(row for row in records if
                      (row["label"], row["task_id"], row["seed"]) == key)
    original = next(row for row in verdicts if
                    (row["label"], row["task_id"], row["seed"]) == key)
    source = extract_kernel_source(generation["completion"])
    source_sha = hashlib.sha256(source.encode()).hexdigest()
    if (source_sha != original["source_sha256"] or original["status"] != "scored"
            or not original["verdict"].get("all_pass")
            or (original["verdict"].get("geom_speedup") or 0) <= 1.05):
        raise RuntimeError("Frozen source or original strict verdict changed")
    directory = KBV / "012"
    task_py = (directory / "task.py").read_text(encoding="utf-8")
    task_yml = (directory / "task.yml").read_text(encoding="utf-8")
    reference_src = (directory / "reference.py").read_text(encoding="utf-8")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    repeats = []
    for index in range(3):
        result, elapsed = run_triton_verifier_many(
            sandbox, submissions=[source], task_py=task_py, task_yml=task_yml,
            reference_src=reference_src, timeout=600.0, benchmark_baseline="compiled")
        repeats.append({"index": index, "verdict": result[0], "verifier_s": elapsed})
    output = {"task": key, "source_sha256": source_sha,
              "original_verdict": original["verdict"], "repeats": repeats}
    destination = Path("/mnt/checkpoints/broad-transfer-fast-v1/reverify-hit-12-731.json")
    destination.write_text(json.dumps(output, sort_keys=True, indent=2) + "\n")
    volume.commit()
    return {"source_sha256": source_sha,
            "repeats": [{"all_pass": item["verdict"].get("all_pass"),
                         "geom_speedup": item["verdict"].get("geom_speedup")}
                        for item in repeats]}


@app.local_entrypoint()
def main() -> None:
    print("EXTERNAL_HIT_REVERIFY " + json.dumps(reverify.remote(), sort_keys=True))
