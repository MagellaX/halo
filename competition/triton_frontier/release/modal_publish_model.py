"""Publish the already validated merged Halo checkpoint from its Modal Volume.

Use only after the participant approves public release. The HF token is supplied
through the named Modal Secret `halo-hf-release` or, with HALO_RELEASE_FROM_CLI=1,
through a per-launch secret from the signed-in HF client. Never pass it as an
argument, mounted from a file, or written to this repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
MODEL_ID = "alpha69420/halo-kernel-audit-qwen3-4b"
SLUG = "frontier-rl-modal-compiled2-audit-s731-60-merged"
SHARDS = {f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)}
MODEL_FILES = SHARDS | {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "halo_package_manifest.json", "model.safetensors.index.json",
}
PRIVATE_MARKER = re.compile(
    rb"/(?:__modal|mnt/checkpoints|workspace|root|home|tmp)/|[a-z]:\\+Users\\+|halo-private"
    rb"|\b(?:fc|vo|ap)-[a-z0-9]{20,}\b|\b(?:hf|ghp)_[a-z0-9]{25,}", re.I,
)
app = modal.App("halo-kernel-model-release")
volume = modal.Volume.from_name("halo-frontier-cloud", version=2)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("huggingface_hub[hf_xet]>=1.0,<2")
         .add_local_file(str(ROOT.parents[2] / "APACHE-2.0.txt"), "/release/LICENSE")
         .add_local_file(str(ROOT / "model" / "README.md"), "/release/README.md")
         .add_local_file(str(
             ROOT.parent / "results" / SLUG / "release_preflight.json"),
             "/release/release_preflight.json"))
if modal.is_local() and os.environ.get("HALO_RELEASE_FROM_CLI") == "1":
    from huggingface_hub import get_token

    if not get_token():
        raise RuntimeError("Hugging Face CLI login required")
    secret = modal.Secret.from_dict({"HF_TOKEN": get_token()})
else:
    secret = modal.Secret.from_name("halo-hf-release", required_keys=["HF_TOKEN"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_metadata(path: Path) -> bytes:
    data = path.read_bytes()
    # Transformers can record the local directory it loaded. Remove only
    # that provenance field in the upload, never edit the staged checkpoint.
    if path.name in {"config.json", "tokenizer_config.json"}:
        config = json.loads(data)
        for key in ("_name_or_path", "name_or_path"):
            value = config.get(key)
            if isinstance(value, str) and (value.startswith("/") or PRIVATE_MARKER.search(value.encode())):
                del config[key]
                data = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode()
    if PRIVATE_MARKER.search(data):
        raise RuntimeError(f"Private metadata in {path.name}")
    return data


def release_files(directory: Path, expected: dict, card: Path) -> dict[str, Path | bytes]:
    if expected["checkpoint"] != SLUG or set(expected["files"]) != MODEL_FILES:
        raise RuntimeError("Wrong checkpoint or file list in release preflight")
    if (expected["shards"] != len(SHARDS)
            or sum(expected["files"][name]["bytes"] for name in SHARDS) != expected["weight_bytes"]):
        raise RuntimeError("Inconsistent shard sizes in release preflight")
    files: dict[str, Path | bytes] = {"README.md": public_metadata(card)}
    for name, record in expected["files"].items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"Missing or wrong-size release file: {name}")
        if sha256(path) != record["sha256"]:
            raise RuntimeError(f"Release hash mismatch: {name}")
        files[name] = path if name in SHARDS else public_metadata(path)
    return files


@app.function(image=image, volumes={"/mnt/checkpoints": volume},
              secrets=[secret], cpu=4, memory=16384, timeout=7200)
def publish() -> dict:
    from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

    expected = json.loads(Path("/release/release_preflight.json").read_text())
    files = release_files(Path("/mnt/checkpoints") / SLUG, expected, Path("/release/README.md"))
    files["LICENSE"] = Path("/release/LICENSE").read_bytes()
    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.whoami()["name"] != "alpha69420":
        raise RuntimeError("Hugging Face token belongs to the wrong account")
    api.create_repo(repo_id=MODEL_ID, repo_type="model", private=False,
                    exist_ok=True)
    info = api.model_info(MODEL_ID)
    if info.private or {f.rfilename for f in info.siblings} - files.keys() - {".gitattributes"}:
        raise RuntimeError("Release target is private or has unrelated files")
    api.create_commit(
        repo_id=MODEL_ID, repo_type="model", commit_message="Release Halo kernel audit model",
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=source)
                    for name, source in files.items()],
    )
    info = api.model_info(MODEL_ID)
    names = {file.rfilename for file in info.siblings} - {".gitattributes"}
    if info.private or names != files.keys():
        raise RuntimeError("Upload is private or differs from the release file list")
    return {"repo_id": MODEL_ID, "revision": info.sha,
            "files": len(files), "weight_bytes": expected["weight_bytes"],
            "public": True}


@app.local_entrypoint()
def main(publish_now: bool = False) -> None:
    if not publish_now:
        sys.stdout.write("This is a public model release. Pass --publish-now only after approval.\n")
        return
    sys.stdout.write("HALO_MODEL_RELEASE " +
                     json.dumps(publish.remote(), sort_keys=True) + "\n")
