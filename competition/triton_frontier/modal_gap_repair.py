"""Test a mask edit on every matching sampled output. Never modify the original evaluation."""

from __future__ import annotations

import json
import subprocess
import sys

import modal

from competition.triton_frontier import gap_panel as panel
from competition.triton_frontier.gap_repair import bank, repair, softmax
from competition.triton_frontier.modal_eval_rl import image
from competition.triton_frontier.modal_gap_score import PANEL_SHA, PATH, records

app = modal.App("halo-gap-mask-replay")


@app.function(image=image, gpu="H200", cpu=4, memory=32768, max_containers=4, timeout=150, retries=0)
def replay(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, sources, rev = request
    item = panel.case(i)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if device != "NVIDIA H200" or panel.panel_sha() != PANEL_SHA:
        raise ValueError("Hardware or panel mismatch")
    order = sorted(sources)
    task = dict(item["task"], benchmarks=[])
    rows, elapsed = run_triton_verifier_many(
        build_sandbox("local", memory_limit_mb=32768), submissions=[sources[k] for k in order],
        task_py=panel.TASK, task_yml=json.dumps(task), reference_src=item["reference"], timeout=125,
    )
    if any(r["n_tests"] != 3 or "out of memory" in str(r).lower() for r in rows):
        raise ValueError("Invalid intervention")
    return {"id": i, "call": modal.current_function_call_id(), "revision": rev,
            "device": device, "panel": PANEL_SHA, "elapsed": elapsed,
            "outcomes": dict(zip(order, rows, strict=True))}


@app.local_entrypoint()
def main(logits: bool = False):
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    target = PATH / ("logits" if logits else "remask")
    edit = softmax if logits else repair
    target.mkdir(exist_ok=True)
    jobs = [(i, bank(draw, edit), rev) for i, draw in records(PATH).items()
            if bank(draw, edit) and not (target / f"{i:03d}.json").exists()]
    for n, record in enumerate(replay.map(jobs, order_outputs=False), 1):
        with (target / f"{record['id']:03d}.json").open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        if n % 6 == 0 or n == len(jobs):
            sys.stdout.write(f"MASK {n}/{len(jobs)}\n")
            sys.stdout.flush()
