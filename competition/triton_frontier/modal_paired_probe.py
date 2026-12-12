"""Verify the official Halo trainer and SGLang runtimes coexist on Modal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-triton-paired-image-probe")
image = modal.Image.from_dockerfile(
    Path(__file__).with_name("Dockerfile.modal-paired"),
    context_dir=Path(__file__).parent,
).entrypoint([])


@app.function(image=image, timeout=300)
def inspect() -> dict:
    commands = {
        "trainer": ["/usr/bin/python", "-c", "import halo, torch; print(torch.__version__)"],
        "server": ["/opt/sglang/bin/python", "-c",
                   "import sglang, torch; print(torch.__version__)"],
    }
    result = {}
    for name, command in commands.items():
        completed = subprocess.run(command, text=True, capture_output=True,
                                   timeout=120, check=False)
        result[name] = {"returncode": completed.returncode,
                        "stdout": completed.stdout[-1000:], "stderr": completed.stderr[-1500:]}
    return result


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(inspect.remote(), sort_keys=True) + "\n")
