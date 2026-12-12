"""GPU replay for the diagnostic in countertest.py. No checkpoint volume or keys required."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import modal

from competition.triton_frontier.countertest import ARCHIVE, PANEL_SEED, PANEL_SHA, plan, request_digest, summarize
from competition.triton_frontier.modal_eval_rl import image

app = modal.App("halo-countertest")


@app.function(image=image, gpu="H200", cpu=4, memory=32768, timeout=300, max_containers=4, retries=0)
def check(target: str, sources: dict, panel_seed: int, panel_sha: str):
    # Import the GPU verifier inside the container with the mounted competition code.
    sys.path.insert(0, "/workspace")
    from competition.triton_frontier.contrast_panel import build_contrast_panel  # noqa: PLC0415
    from competition.triton_gate.verifier import run_triton_verifier_many  # noqa: PLC0415
    from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415

    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    with TemporaryDirectory() as td:
        panel = Path(td) / "panel"
        cases = build_contrast_panel(panel, panel_seed)
        if (hashlib.sha256((panel / "panel.json").read_bytes()).hexdigest() != panel_sha
                or target not in {c["case"] for c in cases} or not 1 <= len(sources) <= 36
                or any(hashlib.sha256(s.encode()).hexdigest() != k for k, s in sources.items())):
            raise ValueError("Unrecognized task or kernel")
        case = panel / target
        sandbox = build_sandbox("local", memory_limit_mb=32768)
        hashes = sorted(sources)
        verdicts, elapsed = run_triton_verifier_many(
            sandbox, submissions=[sources[k] for k in hashes],
            task_py=(case / "task.py").read_text(encoding="utf-8"),
            task_yml=(case / "task.yml").read_text(encoding="utf-8"),
            reference_src=(case / "reference.py").read_text(encoding="utf-8"),
            timeout=240.0, benchmark_baseline="eager",
        )
    return {"target": target, "device": device, "panel_sha256": panel_sha,
            "call_id": modal.current_function_call_id(), "elapsed_s": elapsed,
            "outcomes": dict(zip(hashes, verdicts, strict=True))}


@app.local_entrypoint()
def main():
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    requests, draws = plan()
    scratch = Path(mkdtemp(prefix="halo-countertest-"))
    sys.stdout.write(f"Staging individual call records in {scratch}\n")
    jobs = {k: check.spawn(k, sources, PANEL_SEED, PANEL_SHA) for k, sources in sorted(requests.items())}
    meta = {"panel_sha256": PANEL_SHA, "code_revision": revision, "request_sha256": request_digest(requests)}
    (scratch / "meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    calls, failed = [], []
    for k, job in jobs.items():
        try:
            result = job.get()
            (scratch / f"{k}.json").write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
            calls.append(result)
        except Exception as e:
            failed.append(f"{k}: {e!r}")
    if failed:
        raise RuntimeError("\n".join(failed))
    archive = {**meta, "calls": calls}
    report = summarize(requests, draws, archive)
    with ARCHIVE.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(archive, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("COUNTERTEST " + json.dumps(report["by_policy"], sort_keys=True) + "\n")
