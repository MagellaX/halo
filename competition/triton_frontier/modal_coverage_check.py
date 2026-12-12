"""Verify image, reward plumbing and data construction on cloud CPUs before requesting GPU pairs."""

from __future__ import annotations

import subprocess
import sys

import modal

from competition.triton_frontier.modal_paired_rl import image

app = modal.App("halo-coverage-readiness")


@app.function(image=image, cpu=4, memory=16384, timeout=300)
def check():
    sys.path.insert(0, "/workspace")
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from competition.triton_frontier.coverage_data import prepare_coverage  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        digest = prepare_coverage(Path(tmp))["dataset_sha256"]
    cmd = ["/usr/bin/python", "-m", "unittest", "competition.triton_frontier.test_coverage_rl"]
    process = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(process.stderr[-1400:])
    return {"dataset": digest, "tests": process.stderr[-150:]}


@app.local_entrypoint()
def main():
    sys.stdout.write(str(check.remote()) + "\n")
