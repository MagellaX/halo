"""Stage the six public kernel inputs at a fixed revision, without loading Hub credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

DATASET_ID = "alpha69420/halo-kernel-audit-data"
REVISION = "35824d6358ad57971aed50cc914d783b16a8d245"
RELEASE = Path(__file__).resolve().parents[1] / "results/release-data-compiled2"
MANIFEST_SHA256 = "1baaa3bc6fd9e6990139c1609cce16dc7fe92604bbcdaa2d6498879b9f935a2e"
CONTRAST_MANIFEST_SHA256 = "af7db825e59dd33994367d9ee2869f3e93a08a3a51e88f76089d982011bf677d"
SFT_FILES = ("curriculum_sft.jsonl", "frontier_sft.jsonl")
RL_FILE = "selected_rl_prompts.jsonl"
CONTRAST_FILE = "contrast-eval-638973155.jsonl"
DATA_FILES = (*SFT_FILES, RL_FILE, "fresh_eval.jsonl", "novel_eval.jsonl", CONTRAST_FILE)


def read_manifest(release: Path, *, contrast: bool = False) -> bytes:
    """Verify the checked-in metadata before trusting its filenames and hashes."""
    name = "contrast-manifest.json" if contrast else "manifest.json"
    expected = CONTRAST_MANIFEST_SHA256 if contrast else MANIFEST_SHA256
    path = release / name
    if path.is_symlink():
        raise RuntimeError(f"Unexpected manifest symlink at {path}")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"Release manifest hash mismatch at {path}")
    return data


def verify_input(name: str, data: bytes, record: dict) -> None:
    if hashlib.sha256(data).hexdigest() != record["sha256"] or len(data.splitlines()) != record["rows"]:
        raise RuntimeError(f"Release input hash or row count mismatch for {name}")


def _download(name: str) -> bytes:
    if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}:
        raise FileNotFoundError(f"{name} is missing. Run fetch_inputs while online to populate the cache.")
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{name}"
    for delay in (1, 2, 0):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read(1 << 20)
        except OSError as exc:
            if not delay or (isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429):
                raise RuntimeError(f"Could not download {url} anonymously") from exc
            time.sleep(delay)
    raise RuntimeError(f"Exhausted retries for {url}")


def _stage(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_bytes(data)
        staged.replace(path)


def fetch_inputs(names: tuple[str, ...] = DATA_FILES, *, output: Path | None = None, release: Path = RELEASE) -> Path:
    """Return the staged training directory. The contrast file sits beside it."""
    if not names or not set(names) <= set(DATA_FILES):
        raise ValueError("Expected a nonempty selection of released JSONL files")
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    output = output or home / "halo-kernel-audit-data" / REVISION
    directory = output / RELEASE.name
    for contrast, target in ((False, directory), (True, output)):
        selected = [name for name in names if (name == CONTRAST_FILE) == contrast]
        if not selected:
            continue
        manifest = read_manifest(release, contrast=contrast)
        records = json.loads(manifest)["files"]
        metadata = target / ("contrast-manifest.json" if contrast else "manifest.json")
        if metadata.exists() or metadata.is_symlink():
            read_manifest(target, contrast=contrast)
        else:
            _stage(metadata, manifest)
        for name in selected:
            path = target / name
            if path.is_symlink():
                raise RuntimeError(f"Unexpected release input symlink at {path}")
            if path.exists():
                verify_input(name, path.read_bytes(), records[name])
                continue
            data = _download(name)
            verify_input(name, data, records[name])
            _stage(path, data)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Parent of release-data-compiled2 (defaults to the HF cache)")
    args = parser.parse_args()
    directory = fetch_inputs(output=args.output)
    sys.stdout.write(json.dumps({"revision": REVISION, "release": str(directory),
                                 "contrast": str(directory.parent / CONTRAST_FILE)}) + "\n")


if __name__ == "__main__":
    main()
