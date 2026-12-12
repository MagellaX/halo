"""Inspect the merged model on Modal before an external release."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import modal

SLUG = "frontier-rl-modal-compiled2-audit-s731-60-merged"
app = modal.App("halo-triton-frontier-release-preflight")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@app.function(image=image, volumes={"/mnt/checkpoints": volume}, cpu=2,
              memory=8192, timeout=1800)
def inspect() -> dict:
    directory = Path("/mnt/checkpoints") / SLUG
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    expected = set(index["weight_map"].values())
    actual = {path.name for path in directory.glob("*.safetensors")}
    if not expected or actual != expected:
        raise RuntimeError(f"Checkpoint shard mismatch: expected={sorted(expected)}, actual={sorted(actual)}")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "halo_package_manifest.json"}
    missing = sorted(name for name in required if not (directory / name).is_file())
    if missing:
        raise RuntimeError(f"Checkpoint files missing: {missing}")
    packaged = json.loads((directory / "halo_package_manifest.json").read_text(encoding="utf-8"))
    files = {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
             for path in sorted(directory.iterdir()) if path.is_file()}
    total = sum(files[name]["bytes"] for name in expected)
    if total != packaged["weight_bytes"] or len(expected) != packaged["shard_count"]:
        raise RuntimeError("Checkpoint weight sizes disagree with the packaging manifest")
    return {"checkpoint": SLUG, "files": files, "weight_bytes": total,
            "weights": len(index["weight_map"]), "shards": len(expected)}


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write("HALO_RELEASE_PREFLIGHT " + json.dumps(inspect.remote(), sort_keys=True) + "\n")
