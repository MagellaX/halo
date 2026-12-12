"""Run the same frozen general-capability panel on three checkpoint stages on Modal."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

from competition.triton_frontier.modal_contrast import MODELS, ORIGINAL, STORE, image, volume

app = modal.App("halo-regression-checks")


def suite_command(name: str) -> list[str]:
    module = "math_confirmation" if name.startswith("halo-math-") else "regression_suite"
    if name.startswith("halo-format-"):
        module = "math_format_control"
    if name.startswith("halo-python-"):
        module = "python_output"
    if name.startswith("halo-example-"):
        module = "math_example"
    return ["python3", "-u", "-m", f"competition.triton_frontier.{module}"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, cpu=2, memory=16384,
              timeout=900, retries=0)
def prepare(name: str) -> str:
    path = STORE / name
    if path.exists():
        raise FileExistsError(path)
    subprocess.run([*suite_command(name), "--prepare-only", "--output", str(path)], cwd="/workspace", check=True)
    panel = path / "panel.jsonl"
    if not panel.is_file() or not (path / "manifest.json").is_file():
        raise FileNotFoundError(path)
    volume.commit()
    return digest(panel)


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, cpu=4, memory=32768,
              gpu="H200", timeout=2100, retries=0, max_containers=3)
def evaluate(name: str, panel_sha: str, variant: str, attempt: int, revision: str) -> dict:
    volume.reload()
    panel = STORE / name / "panel.jsonl"
    if digest(panel) != panel_sha:
        raise ValueError("Panel digest mismatch")
    model = STORE / MODELS[variant]
    output = STORE / f"{name}-{variant}-r{attempt}"
    if output.exists() or not (model / "config.json").is_file():
        raise RuntimeError(f"Check checkpoint and output path for {variant}")
    started = time.monotonic()
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    command = [*suite_command(name), "--model", str(model), "--tokenizer", str(STORE / ORIGINAL),
               "--panel", str(panel), "--output", str(output)]
    record = {"variant": variant, "device": device, "panel_sha256": panel_sha,
              "call_id": modal.current_function_call_id(), "command": command, "revision": revision}
    sys.stdout.write("REGRESSION_START " + json.dumps(record) + "\n")
    sys.stdout.flush()
    try:
        subprocess.run(command, cwd="/workspace", check=True)
        if not (output / "results.jsonl").is_file() or not (output / "summary.json").is_file():
            raise FileNotFoundError(output)
        if digest(panel) != panel_sha:
            raise ValueError("Panel changed during evaluation")
        record["results_sha256"] = digest(output / "results.jsonl")
        record["elapsed"] = time.monotonic() - started
        (output / "job.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return {"variant": variant, "elapsed": record["elapsed"], "output": output.name,
                "panel_sha256": panel_sha, "results_sha256": record["results_sha256"]}
    finally:
        volume.commit()


@app.local_entrypoint()
def main(panel_version: int = 1, attempt: int = 1, existing_sha: str = "", math_only: bool = False,
         format_only: bool = False, python_only: bool = False, example_only: bool = False,
         variants: str = "original,warm,merged") -> None:
    names = variants.split(",")
    if not set(names) <= set(MODELS) or len(set(names)) != len(names) or min(panel_version, attempt) < 1:
        raise ValueError("Invalid checkpoint list or output version")
    folder = f"halo-math-v{panel_version}" if math_only else f"halo-regression-v{panel_version}"
    if format_only:
        if math_only or set(names) != {"original", "merged"}:
            raise ValueError("Format intervention compares original and merged only")
        folder = f"halo-format-v{panel_version}"
    if python_only:
        if math_only or format_only:
            raise ValueError("Select one evaluation at a time")
        folder = f"halo-python-v{panel_version}"
    if example_only:
        if math_only or format_only or python_only or set(names) != set(MODELS):
            raise ValueError("Example check requires all three stages and no other panel")
        folder = f"halo-example-v{panel_version}"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sha = existing_sha or prepare.remote(folder)
    sys.stdout.write(f"REGRESSION_PANEL {folder} {sha}\n")
    sys.stdout.flush()
    calls = {key: evaluate.spawn(folder, sha, key, attempt, revision) for key in names}
    sys.stdout.write("REGRESSION_CALLS " + json.dumps({k: c.object_id for k, c in calls.items()}) + "\n")
    sys.stdout.flush()
    errors = []
    for key, call in calls.items():
        try:
            sys.stdout.write("REGRESSION_DONE " + json.dumps(call.get(), sort_keys=True) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            errors.append(f"{key}: {exc!r}")
    if errors:
        raise RuntimeError("\n".join(errors))
