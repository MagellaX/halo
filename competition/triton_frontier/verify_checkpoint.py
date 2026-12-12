"""Require every indexed weight shard and tokenizer before using a merged model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def verify(directory: Path) -> dict:
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    actual = {path.name for path in directory.glob("*.safetensors")}
    missing = sorted(shards - actual)
    extra = sorted(actual - shards)
    if missing or extra or not shards:
        raise RuntimeError(f"Merged checkpoint shard mismatch: missing={missing}, extra={extra}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (directory / name).is_file():
            raise RuntimeError(f"Merged checkpoint missing {name}")
    sizes = {name: (directory / name).stat().st_size for name in sorted(shards)}
    if any(size < 1_000_000 for size in sizes.values()):
        raise RuntimeError("Merged weight shard is unexpectedly small")
    return {"directory": str(directory), "weights": len(index["weight_map"]),
            "shards": sizes, "total_weight_bytes": sum(sizes.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    sys.stdout.write("MERGED_CHECKPOINT_VERIFIED " + json.dumps(verify(args.directory), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
