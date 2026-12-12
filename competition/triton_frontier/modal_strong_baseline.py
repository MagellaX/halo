"""Calibrate Triton teacher speed against eager and compiled PyTorch on Modal.

Run from the repository root with ``modal run competition/triton_frontier/modal_strong_baseline.py``.
This benchmarks the original frozen held-out programs, not model generations.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

try:
    ROOT = Path(__file__).resolve().parents[2]
except IndexError:
    ROOT = Path("/workspace")
PANEL = (ROOT / "competition" / "triton_frontier" / "panel.py"
         if modal.is_local() else Path("/workspace/panel.py"))
OUT = ROOT / "competition" / "triton_frontier" / "results" / "modal-strong-baseline.json"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-triton-strong-baseline")
image = (modal.Image.from_registry(IMAGE).entrypoint([])
         .add_local_file(str(PANEL), "/workspace/panel.py"))


@app.function(image=image, gpu="H200", timeout=3600)
def benchmark() -> dict:
    import importlib.util  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import time  # noqa: PLC0415

    import torch  # noqa: PLC0415
    import triton.testing  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("frontier_panel", "/workspace/panel.py")
    panel_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel_module)
    if not torch.cuda.is_available():
        raise RuntimeError("Modal did not provide the requested CUDA GPU")
    gpu = torch.cuda.get_device_name()
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp) / "panel"
        cases = [case for case in panel_module.build_panel(directory)
                 if case["split"] == "holdout"]
        panel_sha = (directory / "panel.sha256").read_text().strip()
        if panel_sha != "7938f79473050fae0398d2bcbd2553c0ec156d823274ca2557df5e90d568c80b":
            raise RuntimeError("Original frontier panel changed")
        if len(cases) != 14:
            raise RuntimeError(f"Expected 14 original held-out cases, got {len(cases)}")
        for case in cases:
            reference_path = directory / case["case"] / "reference.py"
            teacher_path = directory / case["case"] / "teacher.py"
            ref_spec = importlib.util.spec_from_file_location("reference", reference_path)
            ref = importlib.util.module_from_spec(ref_spec)
            ref_spec.loader.exec_module(ref)
            teacher_spec = importlib.util.spec_from_file_location("teacher", teacher_path)
            teacher = importlib.util.module_from_spec(teacher_spec)
            teacher_spec.loader.exec_module(teacher)
            compiled = torch.compile(ref.ref_kernel, fullgraph=True, mode="default")
            import yaml  # noqa: PLC0415
            task = yaml.safe_load((directory / case["case"] / "task.yml").read_text())
            for test in task["benchmarks"]:
                data = ref.generate_input(**test)
                expected = ref.ref_kernel(data)
                actual = teacher.custom_kernel(data)
                if not torch.allclose(actual, expected, atol=1e-3, rtol=1e-3):
                    raise RuntimeError(f"Teacher failed {case['case']} {test}")
                try:
                    compiled_out = compiled(data)
                    if not torch.allclose(compiled_out, expected, atol=1e-3, rtol=1e-3):
                        raise RuntimeError("Compiled PyTorch changed the answer")
                    torch.cuda.synchronize()
                    eager_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=ref.ref_kernel, x=data: fn(x), rep=3, return_mode="median")
                    compiled_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=compiled, x=data: fn(x), rep=3, return_mode="median")
                    triton_ms = triton.testing.do_bench_cudagraph(
                        lambda fn=teacher.custom_kernel, x=data: fn(x), rep=3, return_mode="median")
                    row = {"case": case["case"], "family": case["family"],
                           "shape": test, "eager_ms": eager_ms,
                           "compiled_ms": compiled_ms, "triton_ms": triton_ms,
                           "teacher_vs_eager": eager_ms / triton_ms,
                           "teacher_vs_compiled": compiled_ms / triton_ms}
                except Exception as exc:
                    row = {"case": case["case"], "family": case["family"],
                           "shape": test, "error": f"{type(exc).__name__}: {exc}"}
                rows.append(row)
    return {"gpu": gpu, "torch": torch.__version__, "triton": triton.__version__,
            "source": "original_frontier_holdout_teacher", "panel_sha256": panel_sha,
            "rows": rows, "recorded_unix_s": time.time()}


@app.local_entrypoint()
def main() -> None:
    result = benchmark.remote()
    result["source_sha"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    good = [row for row in result["rows"] if "error" not in row]
    sys.stdout.write(json.dumps({"artifact": str(OUT), "gpu": result["gpu"],
                                 "rows": len(result["rows"]), "measured": len(good),
                                 "errors": len(result["rows"]) - len(good)}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
