"""Check whether the Halo SGLang image also contains the training runtime."""

from __future__ import annotations

import json
import sys

import modal

app = modal.App("halo-triton-server-runtime-probe")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0").entrypoint([])


@app.function(image=image, timeout=120)
def inspect_runtime() -> dict:
    import importlib.util  # noqa: PLC0415

    return {name: importlib.util.find_spec(name) is not None
            for name in ("sglang", "halo", "torch", "transformers", "triton")}


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(inspect_runtime.remote(), sort_keys=True) + "\n")
