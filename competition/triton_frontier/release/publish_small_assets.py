"""Publish the prepared Halo dataset or static writeup after participant approval."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parents[2]))

from competition.triton_frontier.release.build_evidence import space_directory as build_space  # noqa: E402

DATASET_ID = "alpha69420/halo-kernel-audit-data"
SPACE_ID = "alpha69420/halo-kernel-audit-writeup"
DATA_FILES = {
    "curriculum_sft.jsonl", "frontier_sft.jsonl", "selected_rl_prompts.jsonl",
    "fresh_eval.jsonl", "novel_eval.jsonl",
}
PUBLIC_FILES = {
    "dataset": DATA_FILES | {"README.md", "manifest.json", "LICENSE"},
    "space": {"README.md", "index.html"},
}
PRIVATE_MARKER = re.compile(
    rb"/(?:__modal|mnt/checkpoints|workspace|root|home)/|[a-z]:\\+Users\\+|halo-private"
    rb"|\b(?:fc|vo|ap)-[a-z0-9]{20,}\b|\b(?:hf|ghp)_[a-z0-9]{25,}", re.I,
)


def validate_bundle(asset: str, directory: Path) -> None:
    if {f.name for f in directory.iterdir()} != PUBLIC_FILES[asset]:
        raise RuntimeError(f"Unexpected or missing files in the {asset} bundle")
    for name in PUBLIC_FILES[asset]:
        path = directory / name
        if path.is_symlink() or not path.is_file() or PRIVATE_MARKER.search(path.read_bytes()):
            raise RuntimeError(f"Unsafe release file: {name}")
    if asset == "space" and "sdk: static" not in (directory / "README.md").read_text(encoding="utf-8"):
        raise RuntimeError("Missing static Space metadata")


def space_directory(output: Path) -> Path:
    directory = build_space(output)
    # Job identifiers are useful in private experiment logs only. Leave every
    # measurement and all model-generated source unchanged in the viewer.
    page = directory / "index.html"
    html = re.sub(rb'("call_id"\s*:\s*)"fc-[A-Za-z0-9]{20,}"', rb'\1null', page.read_bytes())
    page.write_bytes(html)
    validate_bundle("space", directory)
    return directory


def dataset_directory(output: Path | None = None) -> Path:
    directory = ROOT.parent / "results" / "release-data-compiled2"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["files"]) != DATA_FILES:
        raise RuntimeError("Release dataset file list has changed")
    if any((directory / name).is_symlink() for name in PUBLIC_FILES["dataset"]):
        raise RuntimeError("Symlinks are not allowed in release data")
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    for name, record in manifest["files"].items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        # Git can check JSONL out with CRLF on Windows. The generator's
        # manifest hashes the canonical LF bytes that belong on the Hub.
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise RuntimeError(f"Release dataset hash mismatch: {name}")
        if len(data.splitlines()) != record["rows"]:
            raise RuntimeError(f"Release dataset row count mismatch: {name}")
        if output is not None:
            (output / name).write_bytes(data)
    if output is not None:
        for name in ("README.md", "manifest.json", "LICENSE"):
            (output / name).write_bytes(
                (directory / name).read_bytes().replace(b"\r\n", b"\n"))
    validate_bundle("dataset", output or directory)
    return output or directory


def publish(asset: str) -> dict:
    expected = PUBLIC_FILES[asset]
    api = HfApi()
    if api.whoami()["name"] != "alpha69420":
        raise RuntimeError("Hugging Face login belongs to the wrong account")
    with TemporaryDirectory(prefix="halo-release-") as temporary:
        repo_type, repo_id, folder = (
            ("dataset", DATASET_ID, dataset_directory(Path(temporary)))
            if asset == "dataset" else ("space", SPACE_ID, space_directory(Path(temporary)))
        )
        api.create_repo(repo_id=repo_id, repo_type=repo_type,
                        space_sdk="static" if asset == "space" else None,
                        private=False, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        extra = {f.rfilename for f in info.siblings} - expected - {".gitattributes"}
        # A newly created static Space includes a sample page and stylesheet.
        # Only replace the known, unmodified Hub template in the same commit.
        template = (asset == "space" and extra == {"style.css"} and
                    {f.rfilename: f.blob_id for f in api.space_info(
                        repo_id, revision=info.sha, files_metadata=True).siblings
                     if f.rfilename != ".gitattributes"} == {
                        "index.html": "b0c4b3666032a737f3903db53e6a8a9272483e28",
                        "style.css": "114adf441e9032febb46bc056b2a8bb651075f0d",
                        "README.md": "2fa2766a1eb6fbc0da5d0e90b80035142ba4d9dc",
                    })
        if info.private or (extra and not template):
            raise RuntimeError("Release target is private or has unrelated files")
        api.upload_folder(folder_path=str(folder), repo_id=repo_id,
                          repo_type=repo_type, allow_patterns=sorted(expected),
                          parent_commit=info.sha, delete_patterns=["style.css"] if template else None,
                          commit_message=f"Release Halo kernel audit {asset}")
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        names = {file.rfilename for file in info.siblings} - {".gitattributes"}
        if info.private or expected != names:
            raise RuntimeError("Upload is private or differs from the release file list")
        return {"asset": asset, "repo_id": repo_id, "revision": info.sha,
                "files": sorted(expected), "public": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("dataset", "space"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--publish-now", action="store_true")
    action.add_argument("--preview", type=Path, help="Write the complete local bundle to a new folder")
    args = parser.parse_args()
    if not args.publish_now:
        with TemporaryDirectory(prefix="halo-preview-") as temp:
            if args.preview is not None:
                args.preview.mkdir(parents=True, exist_ok=False)
            dataset_directory()
            builder = dataset_directory if args.asset == "dataset" else space_directory
            folder = builder(args.preview or Path(temp))
            sys.stdout.write(json.dumps({
                "asset": args.asset, "folder": str(args.preview) if args.preview else None,
                "files": sorted(p.name for p in folder.iterdir() if p.is_file()),
                "action": "prepared, not published",
            }, sort_keys=True) + "\n")
        return
    sys.stdout.write("HALO_ASSET_RELEASE " +
                     json.dumps(publish(args.asset), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
