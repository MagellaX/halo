"""Measure frozen kernel rollouts against compiled PyTorch on Modal H200."""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
SCREEN = "frontier-frontier-sft-step20-1d0d93bf3712-step20-t0p8-p0p95-screen-542fd61b8b2d"
OUTPUT = ROOT / "competition" / "triton_frontier" / "results" / "frontier-compiled-reward-screen-dedup.json"
VOLUME = modal.Volume.from_name("halo-frontier-cloud", version=2)
app = modal.App("halo-triton-compiled-reward-screen")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@app.function(image=image, volumes={"/mnt/checkpoints": VOLUME}, gpu="H200",
              cpu=8, memory=65536, timeout=3600)
def benchmark() -> dict:
    import torch  # noqa: PLC0415
    import triton  # noqa: PLC0415
    import triton.testing  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    screen = Path("/mnt/checkpoints") / SCREEN
    summary = json.loads((screen / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (screen / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    panel = json.loads((screen / "panel" / "panel.json").read_text(encoding="utf-8"))
    families = {case["case"]: case["family"] for case in panel["cases"]}
    if summary.get("panel") != "frontier" or len(records) != 40 or any(
        len(row["siblings"]) != 4 for row in records
    ) or any(row["case"] not in families for row in records):
        raise RuntimeError("Frozen screen is incomplete or changed")
    results = []
    with tempfile.TemporaryDirectory() as temp:
        for group_index, row in enumerate(records):
            case_dir = screen / "panel" / row["case"]
            task = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
            reference = load_module(case_dir / "reference.py", f"reference_{group_index}")
            compiled = torch.compile(reference.ref_kernel, fullgraph=True, mode="default")
            group = {"case": row["case"], "family": families[row["case"]], "siblings": []}
            measured = {}
            for sibling_index, sibling in enumerate(row["siblings"]):
                item = {"source_sha256": sibling["source_sha256"],
                        "archived_full_pass": bool(sibling["verdict"].get("all_pass")),
                        "archived_eager_speedup": sibling["verdict"].get("geom_speedup"),
                        "shapes": []}
                if not item["archived_full_pass"]:
                    group["siblings"].append(item)
                    continue
                if item["source_sha256"] in measured:
                    item.update(measured[item["source_sha256"]])
                    group["siblings"].append(item)
                    continue
                candidate_path = Path(temp) / f"candidate_{group_index}_{sibling_index}.py"
                candidate_path.write_text(sibling["source"], encoding="utf-8")
                try:
                    candidate = load_module(candidate_path, f"candidate_{group_index}_{sibling_index}")
                    for shape in task["benchmarks"]:
                        data = reference.generate_input(**shape)
                        expected = reference.ref_kernel(data)
                        actual = candidate.custom_kernel(data)
                        if not torch.allclose(actual, expected, atol=1e-3, rtol=1e-3):
                            raise RuntimeError("Candidate failed the archived benchmark shape")
                        if not torch.allclose(compiled(data), expected, atol=1e-3, rtol=1e-3):
                            raise RuntimeError("Compiled reference changed the answer")
                        ratios = []
                        compiled_times = []
                        kernel_times = []
                        for repeat in range(5):
                            if repeat % 2 == 0:
                                compiled_ms = triton.testing.do_bench_cudagraph(
                                    lambda x=data, fn=compiled: fn(x), rep=20, return_mode="median")
                                kernel_ms = triton.testing.do_bench_cudagraph(
                                    lambda x=data, fn=candidate.custom_kernel: fn(x), rep=20,
                                    return_mode="median")
                            else:
                                kernel_ms = triton.testing.do_bench_cudagraph(
                                    lambda x=data, fn=candidate.custom_kernel: fn(x), rep=20,
                                    return_mode="median")
                                compiled_ms = triton.testing.do_bench_cudagraph(
                                    lambda x=data, fn=compiled: fn(x), rep=20, return_mode="median")
                            compiled_times.append(compiled_ms)
                            kernel_times.append(kernel_ms)
                            ratios.append(compiled_ms / kernel_ms)
                        item["shapes"].append({"shape": shape, "compiled_ms": compiled_times,
                                               "kernel_ms": kernel_times, "ratios": ratios,
                                               "vs_compiled": statistics.median(ratios)})
                    item["geom_vs_compiled"] = math.exp(statistics.fmean(
                        math.log(shape["vs_compiled"]) for shape in item["shapes"]
                    ))
                except Exception as exc:
                    item["error"] = f"{type(exc).__name__}: {exc}"
                measured[item["source_sha256"]] = {
                    key: value for key, value in item.items() if key in {"shapes", "geom_vs_compiled", "error"}
                }
                group["siblings"].append(item)
            results.append(group)
            sys.stdout.write("COMPILED_REWARD_GROUP " + json.dumps({
                "group": group_index, "case": row["case"],
                "archived_correct": sum(x["archived_full_pass"] for x in group["siblings"]),
                "benchmarked": sum("geom_vs_compiled" in x for x in group["siblings"]),
                "unique_benchmarked": sum("geom_vs_compiled" in x for x in measured.values()),
            }, sort_keys=True) + "\n")
            sys.stdout.flush()
    return {"screen": SCREEN, "panel_sha256": summary["panel_sha256"],
            "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "triton": str(triton.__version__), "timing_repeats": 5,
            "timing_rep_ms": 20, "groups": results}


@app.local_entrypoint()
def main() -> None:
    result = benchmark.remote()
    result["source_sha"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write("COMPILED_REWARD_SCREEN " + json.dumps({
        "artifact": str(OUTPUT), "gpu": result["gpu"], "groups": len(result["groups"]),
        "correct_benchmarked": sum("geom_vs_compiled" in sibling
                                   for group in result["groups"] for sibling in group["siblings"]),
    }, sort_keys=True) + "\n")
    sys.stdout.flush()
