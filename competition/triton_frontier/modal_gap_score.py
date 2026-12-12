"""Score all four candidate groups per task. Isolate submissions from checkpoints and billing credentials."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import modal

from competition.triton_frontier import gap_panel as panel
from competition.triton_frontier.modal_eval_rl import image
from competition.triton_frontier.modal_gap_draw import DRAWS, MODEL, PANEL_SHA, SHARDS

app = modal.App("halo-gap-score")
PATH = Path(__file__).resolve().parent / "results/gap-v1"


def records(root):
    result = {}
    for s in range(SHARDS):
        bundle = json.loads((root / f"draw-{s}.json").read_bytes())
        if (bundle["shard"] != s or bundle["panel"] != PANEL_SHA or bundle["model"] != MODEL
                or bundle["device"] != "NVIDIA H200" or len(bundle["records"]) != panel.COUNT // SHARDS):
            raise ValueError("Generation metadata mismatch")
        for j, item in enumerate(bundle["records"]):
            i = s + j * SHARDS
            if (i != item["id"] or item["prompt_sha256"] != panel.case(i)["prompt_sha256"]
                    or len(item["siblings"]) != DRAWS
                    or any(panel._sha(x["source"]) != x["digest"] for x in item["siblings"])):
                raise ValueError("Unexpected sample")
            result[i] = item
    return result


def sources(item, draw):
    samples = [r["source"] for r in draw["siblings"]]
    return {"draw0": samples[:4], "draw1": samples[4:], **panel.candidates(item)}


def validate(v):
    if v["n_tests"] != 3 or v["all_pass"] != (v["n_pass"] == 3):
        raise ValueError("Missing tests")
    if v["all_pass"] and (v["error"] or v["triton_launches"] < 3 or not v["geom_speedup"]
                          or not math.isfinite(v["geom_speedup"]) or v["geom_speedup"] <= 0):
        raise ValueError("Missing GPU timing")
    if "out of memory" in str(v).lower():
        raise RuntimeError("Device memory error")


def evaluate(request, device):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.interpreter_proxy import run_interpreter_proxy  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, draw, revision, repeat = request
    item = panel.case(i)
    if (panel.panel_sha() != PANEL_SHA or item["prompt_sha256"] != draw["prompt_sha256"]
            or draw["id"] != i or any(x["digest"] != panel._sha(x["source"]) for x in draw["siblings"])):
        raise ValueError("Input identity mismatch")
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    groups = sources(item, draw)
    # Rotate group order across shapes to distribute compilation and cache effects.
    order = list(groups)
    order = order[i % 4:] + order[:i % 4]
    report = {"id": i, "panel": PANEL_SHA, "call": modal.current_function_call_id(), "revision": revision,
              "repeat": repeat, "device": device, "groups": {}}
    for key in order:
        if repeat and key != "launch":
            continue
        bank = {panel._sha(src): src for src in groups[key]}
        keys = sorted(bank, key=lambda k: panel._sha(f"{i}/{key}/{repeat}/{k}"))
        cfg = {"submissions": [bank[k] for k in keys], "task_py": panel.TASK,
               "task_yml": json.dumps(item["task"]), "reference_src": item["reference"]}
        if device == "CPU":
            proxy = run_interpreter_proxy(sandbox, **cfg, timeout=120, detailed=True)
            if not proxy["session_ok"]:
                raise RuntimeError(f"Interpreter session failed {i}/{key}: {proxy['results'][0]['error']}")
            outcomes, elapsed = proxy["results"], proxy["wall_s"]
            report["probe"] = proxy["test"]
        else:
            outcomes, elapsed = run_triton_verifier_many(sandbox, **cfg, timeout=180, benchmark_baseline="compiled")
            for v in outcomes:
                validate(v)
        report["groups"][key] = {"outcomes": dict(zip(keys, outcomes, strict=True)), "elapsed": elapsed}
    return report


@app.function(image=image, gpu="H200", memory=32768, cpu=4, timeout=300, max_containers=10, retries=0)
def gpu(request):
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if device != "NVIDIA H200":
        raise RuntimeError(device)
    return evaluate(request, device)


@app.function(image=image, memory=32768, cpu=4, timeout=240, max_containers=8, retries=0)
def cpu(request):
    return evaluate(request, "CPU")


@app.local_entrypoint()
def main(device: str = "cpu", start: int = 0, end: int = panel.COUNT, repeat: int = 0):
    if device not in {"cpu", "gpu"} or not 0 <= start < end <= panel.COUNT or repeat not in {0, 1, 2}:
        raise ValueError("Check range")
    inputs = records(PATH)
    folder = PATH / (device if repeat == 0 else f"{device}-repeat{repeat}")
    folder.mkdir(exist_ok=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    indices = [i for i in range(start, end) if not (folder / f"{i:03d}.json").exists()
               and (not repeat or panel.case(i)["split"] == "test")]
    runner = gpu if device == "gpu" else cpu
    started = time.monotonic()
    failed = []
    for n, report in enumerate(runner.map(
        [(i, inputs[i], rev, repeat) for i in indices], order_outputs=False, return_exceptions=True,
    ), 1):
        if isinstance(report, BaseException):
            failed.append(str(report)[:350])
            sys.stdout.write(f"GAP_ERROR {failed[-1]}\n")
        else:
            i = report["id"]
            with (folder / f"{i:03d}.json").open("x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(report, sort_keys=True) + "\n")
        if n % 8 == 0 or n == len(indices):
            sys.stdout.write(f"GAP_DONE {device} {n}/{len(indices)} failed={len(failed)} "
                             f"wall={time.monotonic()-started:.1f}\n")
        sys.stdout.flush()
    if failed:
        raise RuntimeError(str(failed[:3]))
