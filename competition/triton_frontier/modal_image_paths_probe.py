"""Inspect both official Halo images for a single-container Modal RL pairing."""

from __future__ import annotations

import json
import sys

import modal

app = modal.App("halo-triton-image-paths-probe")
trainer = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
server = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0").entrypoint([])


def paths() -> dict:
    import importlib.util  # noqa: PLC0415

    names = ("sglang", "halo", "torch", "transformers")
    return {"python": sys.executable, "version": sys.version,
            "packages": {name: (str(spec.origin) if (spec := importlib.util.find_spec(name))
                                else None) for name in names},
            "path": sys.path}


@app.function(image=trainer, timeout=120)
def trainer_paths() -> dict:
    return paths()


@app.function(image=server, timeout=120)
def server_paths() -> dict:
    return paths()


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps({"trainer": trainer_paths.remote(),
                                 "server": server_paths.remote()}, sort_keys=True) + "\n")
