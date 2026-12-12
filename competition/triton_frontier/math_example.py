"""Final paired sensitivity check. Keep the original instruction and append one literal example."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import math_confirmation as confirm
from . import regression_suite as suite
from .analyze_math_confirmation import SHA
from .analyze_regression import read_lf

VERSION = "halo-example-v1"
EXAMPLE = "\nFor example, if the answer were 12345, the final line would look like this:\n#### 12345"


def rewrite(parent):
    if suite.digest(parent) != SHA or b"12345" in parent:
        raise ValueError("Expected the frozen remainder with no example answer present")
    rows = confirm.checked_rows(parent)
    for row in rows:
        row["prompt"] += EXAMPLE
    return b"".join((suite.canonical(row) + "\n").encode() for row in rows)


def metadata(data):
    return {"panel_sha256": suite.digest(data), "parent_sha256": SHA, "n": confirm.HOLDOUT,
            "version": VERSION, "suffix": EXAMPLE, "source_sha256": suite.digest(read_lf(Path(__file__))),
            "math_sha256": suite.digest(read_lf(Path(confirm.__file__))),
            "suite_sha256": suite.digest(read_lf(Path(suite.__file__)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    for key in ("output", "panel", "model", "tokenizer"):
        parser.add_argument("--" + key, type=Path, required=key == "output")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Use an unused directory outside the repository")
    if args.prepare_only:
        data = rewrite(confirm.panel_bytes())
    else:
        if not args.panel or not args.model or not args.tokenizer:
            parser.error("Provide a model, tokenizer and panel")
        data = read_lf(args.panel)
        if json.loads(args.panel.with_name("manifest.json").read_bytes()) != metadata(data):
            raise ValueError("Mismatched example protocol")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != confirm.HOLDOUT or any(not r["prompt"].endswith(EXAMPLE) for r in rows):
        raise ValueError("Incomplete panel")
    args.output.mkdir(parents=True)
    (args.output / "manifest.json").write_text(suite.canonical(metadata(data)) + "\n", encoding="utf-8")
    if args.prepare_only:
        (args.output / "panel.jsonl").write_bytes(data)
        return
    summary = confirm.evaluate(rows, args.model, args.tokenizer, args.output)
    summary.update({"version": VERSION, "panel_sha256": suite.digest(data)})
    (args.output / "summary.json").write_text(suite.canonical(summary) + "\n", encoding="utf-8")
    sys.stdout.write("MATH_SUMMARY " + suite.canonical(summary) + "\n")


if __name__ == "__main__":
    main()
