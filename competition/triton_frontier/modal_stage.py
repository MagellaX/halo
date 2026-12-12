"""Stage selected private Halo bucket artifacts into a Modal volume once."""

from __future__ import annotations

import json
import re
import sys

import modal

BUCKET = "alpha69420/halo-kernel-checkpoints"
VOLUME_NAME = "halo-frontier-cloud"
app = modal.App("halo-triton-frontier-stage")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).pip_install(
    "huggingface_hub>=1.8.0")

if modal.is_local():
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face CLI login is needed to read the private checkpoint bucket")
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": token})
else:
    hf_secret = modal.Secret.from_dict({})


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, secrets=[hf_secret],
              cpu=4, memory=16384, timeout=3600)
def stage(slug: str) -> dict:
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if not re.fullmatch(r"[a-z0-9-]+", slug):
        raise ValueError("Unsafe artifact slug")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN was not mounted as a Modal secret")
    destination = Path("/mnt/checkpoints") / slug
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{BUCKET}/{slug}",
                    str(destination)], check=True, stdout=subprocess.DEVNULL)
    volume.commit()
    names = sorted(path.name for path in destination.iterdir())
    return {"slug": slug, "files": names,
            "total_bytes": sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())}


@app.local_entrypoint()
def main(slug: str) -> None:
    result = stage.remote(slug)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
