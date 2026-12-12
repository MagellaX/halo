"""Independent GPU rereads and a CUDA replay at precisely the CPU probe's shape."""

from __future__ import annotations

import json
import subprocess
import sys

import modal

from competition.triton_frontier import gap_panel as panel
from competition.triton_frontier.modal_eval_rl import image
from competition.triton_frontier.modal_gap_score import PANEL_SHA, PATH, records, sources, validate

app = modal.App("halo-gap-confirm")


def request_bank(item, draw, purpose, root):
    bank = {panel._sha(s): s for group in sources(item, draw).values() for s in group}
    if purpose == "prefix":
        stem = f"{item['id']:03d}.json"
        cpu, gpu = (json.loads((root / dev / stem).read_bytes())["groups"] for dev in ("cpu", "gpu"))
        mismatch = {k for group, data in cpu.items() for k, v in data["outcomes"].items()
                    if v["passed"] != gpu[group]["outcomes"][k]["all_pass"]}
        return {k: bank[k] for k in sorted(mismatch)}
    return bank


def inputs_match(item):
    """Test the actual host generator against the full-size second shape, before any candidate execution."""
    import torch  # noqa: PLC0415

    ns = {}
    exec(item["reference"].replace('TEST_DEVICE = "cuda"', 'TEST_DEVICE = "cpu"'), ns)
    spec = item["task"]["tests"][1]
    probe = ns["generate_input"](**{**spec, "rows": 4})
    full = ns["generate_input"](**spec)
    return all(torch.equal(x, y[:4] if y.ndim == 2 else y) for x, y in zip(probe, full, strict=True))


@app.function(image=image, gpu="H200", memory=32768, cpu=4, timeout=240, max_containers=8, retries=0)
def check(request):
    sys.path.insert(0, "/workspace")
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    i, bank, purpose, rev = request
    item = panel.case(i)
    if panel.panel_sha() != PANEL_SHA or any(k != panel._sha(s) for k, s in bank.items()):
        raise ValueError("Wrong panel or candidate")
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if device != "NVIDIA H200":
        raise ValueError(device)
    task = item["task"]
    diagnostic = purpose == "prefix"
    if diagnostic:
        task = {"tests": [{**task["tests"][1], "rows": 4}], "benchmarks": [], "device": "cuda"}
    order = sorted(bank, key=lambda key: panel._sha(f"{purpose}/{i}/{key}"))
    verdicts, elapsed = run_triton_verifier_many(
        build_sandbox("local", memory_limit_mb=32768), submissions=[bank[k] for k in order],
        task_py=panel.TASK, task_yml=json.dumps(task), reference_src=item["reference"], timeout=210,
        benchmark_baseline="eager" if diagnostic else "compiled",
    )
    for v in verdicts:
        if diagnostic:
            if v["n_tests"] != 1 or "out of memory" in str(v).lower():
                raise ValueError("Invalid diagnostic replay")
        else:
            validate(v)
    return {"id": i, "device": device, "panel": PANEL_SHA, "purpose": purpose,
            "task": task, "revision": rev, "call": modal.current_function_call_id(),
            "elapsed": elapsed, "outcomes": dict(zip(order, verdicts, strict=True))}


@app.function(image=image, cpu=4, memory=16384, timeout=300, retries=0)
def prefixes():
    import torch  # noqa: PLC0415

    torch.set_num_threads(2)
    return {"panel": panel.panel_sha(), "call": modal.current_function_call_id(), "torch": str(torch.__version__),
            "exact": [inputs_match(panel.case(i)) for i in range(panel.COUNT)]}


@app.local_entrypoint()
def main(mode: str = "test"):
    if mode not in {"test", "prefix", "train_ties"}:
        raise ValueError(mode)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    draws = records(PATH)
    checks = PATH / "input-prefixes.json"
    if not checks.exists():
        with_result = prefixes.remote()
        with checks.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(with_result, sort_keys=True) + "\n")
    if not all(json.loads(checks.read_bytes())["exact"]):
        raise RuntimeError("Shared input values changed")
    requests = []
    for purpose in (["retest1", "retest2"] if mode == "test" else [mode]):
        target = PATH / purpose
        target.mkdir(exist_ok=True)
        for i, draw in draws.items():
            item = panel.case(i)
            if (target / f"{i:03d}.json").exists() or (mode == "test" and item["split"] != "test"):
                continue
            if mode == "train_ties":
                if item["split"] != "train":
                    continue
                cpu = json.loads((PATH / "cpu" / f"{i:03d}.json").read_bytes())["groups"]
                if not any(sum(v["passed"] for v in cpu[k]["outcomes"].values()) >= 2 for k in ("draw0", "draw1")):
                    continue
            bank = request_bank(item, draw, purpose, PATH)
            if bank:
                requests.append((i, bank, purpose, rev))
    errors = []
    for n, row in enumerate(check.map(requests, order_outputs=False, return_exceptions=True,
                                      wrap_returned_exceptions=False), 1):
        if isinstance(row, BaseException):
            errors.append(str(row)[:380])
            sys.stdout.write(f"RECHECK_ERROR {errors[-1]}\n")
        else:
            dest = PATH / row["purpose"] / f"{row['id']:03d}.json"
            with dest.open("x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        if n % 8 == 0 or n == len(requests):
            sys.stdout.write(f"RECHECK {n}/{len(requests)} errors={len(errors)}\n")
            sys.stdout.flush()
    if errors:
        raise RuntimeError(errors[:2])
