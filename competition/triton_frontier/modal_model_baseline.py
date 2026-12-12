"""Rebenchmark fresh-eval model kernels against compiled PyTorch on Modal H200."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

import modal

try:
    ROOT = Path(__file__).resolve().parents[2]
except IndexError:
    ROOT = Path("/workspace")
OUT = ROOT / "competition" / "triton_frontier" / "results" / "modal-model-baseline.json"
EVAL = "frontier-eval-fresh-step40-9dff5a838450"
VOLUME = modal.Volume.from_name("halo-frontier-cloud", version=2)
app = modal.App("halo-triton-model-baseline")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])


@app.function(image=image, volumes={"/mnt/checkpoints": VOLUME}, gpu="H200", timeout=3600)
def benchmark(eval_slug: str, record_name: str) -> dict:
    import importlib.util  # noqa: PLC0415
    import math  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import triton.testing  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    source_dir = Path("/mnt/checkpoints") / eval_slug
    summary = json.loads((source_dir / "summary.json").read_text())
    if (summary["panel"], summary["panel_sha256"]) != (
        "fresh", "013dfc1bf33dd736aac2c9cacce9bf5a8f2a2650464f6a0ce78a11719960b1fb"
    ):
        raise RuntimeError("Frozen fresh panel changed")
    records = [json.loads(line) for line in (source_dir / f"{record_name}.jsonl").read_text().splitlines()]
    if len(records) != 48:
        raise RuntimeError("Need all 48 fresh evaluation outputs")
    if any(record["label"] != record_name for record in records):
        raise RuntimeError("Evaluation record labels do not match the selected model")
    gpu = torch.cuda.get_device_name()
    outputs = []
    with tempfile.TemporaryDirectory() as temp:
        for index, record in enumerate(records):
            if not record["verdict"]["all_pass"]:
                continue
            case_dir = source_dir / "panel" / record["case"]
            task = yaml.safe_load((case_dir / "task.yml").read_text())
            ref_spec = importlib.util.spec_from_file_location(
                f"reference_{index}", case_dir / "reference.py")
            ref = importlib.util.module_from_spec(ref_spec)
            ref_spec.loader.exec_module(ref)
            candidate_path = Path(temp) / f"candidate_{index}.py"
            candidate_path.write_text(record["source"], encoding="utf-8")
            candidate_spec = importlib.util.spec_from_file_location(f"candidate_{index}", candidate_path)
            candidate = importlib.util.module_from_spec(candidate_spec)
            candidate_spec.loader.exec_module(candidate)
            compiled = torch.compile(ref.ref_kernel, fullgraph=True, mode="default")
            shapes = []
            for bench in task["benchmarks"]:
                data = ref.generate_input(**bench)
                expected = ref.ref_kernel(data)
                try:
                    if not torch.allclose(candidate.custom_kernel(data), expected, atol=1e-3, rtol=1e-3):
                        raise RuntimeError("Previously correct candidate failed on Modal")
                    if not torch.allclose(compiled(data), expected, atol=1e-3, rtol=1e-3):
                        raise RuntimeError("Compiled reference changed the answer")
                    eager_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=ref.ref_kernel, x=data: fn(x), rep=3, return_mode="median")
                    compiled_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=compiled, x=data: fn(x), rep=3, return_mode="median")
                    kernel_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=candidate.custom_kernel, x=data: fn(x), rep=3, return_mode="median")
                    shapes.append({"shape": bench, "eager_ms": eager_ms,
                                   "compiled_ms": compiled_ms, "kernel_ms": kernel_ms,
                                   "vs_eager": eager_ms / kernel_ms,
                                   "vs_compiled": compiled_ms / kernel_ms})
                except Exception as exc:
                    shapes.append({"shape": bench, "error": f"{type(exc).__name__}: {exc}"})
            valid = len(shapes) == len(task["benchmarks"]) and all("error" not in row for row in shapes)
            outputs.append({"case": record["case"], "family": record["family"],
                            "seed": record["seed"], "source_sha256": record["source_sha256"],
                            "shapes": shapes, "all_valid": valid,
                            "geom_vs_compiled": math.exp(statistics.fmean(math.log(row["vs_compiled"])
                                                                  for row in shapes)) if valid else None})
    return {"gpu": gpu, "torch": str(torch.__version__), "triton": str(triton.__version__),
            "eval_slug": eval_slug, "record_name": record_name, "outputs": outputs}


@app.local_entrypoint()
def main(eval_slug: str = EVAL, record_name: str = "adapter") -> None:
    if not eval_slug or "/" in eval_slug or "\\" in eval_slug:
        raise ValueError("Evaluation slug must be a single folder name")
    if record_name not in {"base", "adapter"}:
        raise ValueError(record_name)
    result = benchmark.remote(eval_slug, record_name)
    result["source_sha"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    output = OUT if eval_slug == EVAL else OUT.with_name(f"modal-model-baseline-{eval_slug}.json")
    if record_name == "base":
        output = output.with_name(f"{output.stem}-base.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    valid = [row for row in result["outputs"] if row["all_valid"]]
    sys.stdout.write(json.dumps({"artifact": str(output), "gpu": result["gpu"],
                                 "valid": len(valid), "of": len(result["outputs"]),
                                 "fast_compiled_105": sum(row["geom_vs_compiled"] > 1.05
                                                          for row in valid)}, sort_keys=True) + "\n")
