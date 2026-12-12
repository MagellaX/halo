"""Probe four high-risk real rows without using candidate code to pick them."""

from __future__ import annotations

import json
import subprocess
import sys

import modal

from competition.triton_frontier import gap_panel as panel
from competition.triton_frontier.modal_eval_rl import image
from competition.triton_frontier.modal_gap_score import PANEL_SHA, PATH, records, sources

app = modal.App("halo-gap-four-rows")

PICK = """
    a = {a}
    z = x + a * residual
    u = x * gate + a * residual
    selected = []
    for risk in [z.mean(1).abs(), u.mean(1).abs(), z.amax(1), x.abs().amax(1)]:
        if selected:
            risk[selected] = -float('inf')
        selected.append(int(risk.argmax()))
    return x[selected], residual[selected], weight, gate[selected]
"""


def probe(item):
    def risk(shape):
        n = shape["cols"]
        return ((1 << (n - 1).bit_length()) - n) / n**2

    spec = max(item["task"]["tests"], key=risk)
    a = (2 * item["id"] + 109) / 512
    ref = item["reference"].replace("    stride =", f"    rows = {spec['rows']}\n    stride =")
    marker = "    return x, residual, weight, gate"
    if ref.count(marker) != 1 or f"{a} * residual" not in ref and item["family"] != "sigmoid_mix":
        raise ValueError("Unexpected reference")
    return spec, ref.replace(marker, PICK.format(a=a))


@app.function(image=image, memory=16384, cpu=4, timeout=240, max_containers=8, retries=0)
def score(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.interpreter_proxy import run_interpreter_proxy  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, draw, revision = request
    item = panel.case(i)
    if panel.panel_sha() != PANEL_SHA or draw["prompt_sha256"] != item["prompt_sha256"]:
        raise ValueError("Input identity mismatch")
    spec, ref = probe(item)
    sandbox = build_sandbox("local", memory_limit_mb=16384)
    report = {"id": i, "panel": PANEL_SHA, "call": modal.current_function_call_id(), "revision": revision,
              "device": "CPU", "spec": spec, "ref_sha": panel._sha(ref), "groups": {}}
    for key, programs in sources(item, draw).items():
        if key == "launch":
            continue
        bank = {panel._sha(s): s for s in programs}
        keys = sorted(bank, key=lambda k: panel._sha(f"{i}/{key}/0/{k}"))
        result = run_interpreter_proxy(
            sandbox, submissions=[bank[k] for k in keys], task_py=panel.TASK,
            task_yml=json.dumps({"tests": [spec], "benchmarks": [], "device": "cuda"}),
            reference_src=ref, timeout=120, detailed=True,
        )
        if not result["session_ok"] or result["test"] != {**spec, "rows": 4}:
            raise ValueError("Invalid stress probe")
        report["groups"][key] = {"outcomes": dict(zip(keys, result["results"], strict=True)),
                                 "elapsed": result["wall_s"]}
    return report


@app.local_entrypoint()
def main():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    target = PATH / "stress"
    target.mkdir(exist_ok=True)
    jobs = [(i, draw, rev) for i, draw in records(PATH).items() if not (target / f"{i:03d}.json").exists()]
    for n, r in enumerate(score.map(jobs, order_outputs=False), 1):
        with (target / f"{r['id']:03d}.json").open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        if n % 16 == 0 or n == len(jobs):
            sys.stdout.write(f"STRESS {n}/{len(jobs)}\n")
            sys.stdout.flush()
