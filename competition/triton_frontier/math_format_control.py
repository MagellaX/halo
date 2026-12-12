"""Exploratory prompt intervention on the already scored 1,223-question math panel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import math_confirmation as confirm
from . import regression_suite as suite
from .analyze_math_confirmation import SHA
from .analyze_regression import CHECKPOINTS, CONDITIONS, pair, read_lf

VERSION = "halo-format-v1"
STAGES = ("original", "merged")
EXACT = ("\nShow your reasoning briefly. On the final line write exactly four hash characters, "
         "one space and the numeric answer. Do not put anything after the number, including hash characters.")


def rewrite(data: bytes) -> bytes:
    if suite.digest(data) != SHA:
        raise ValueError("Expected the frozen math remainder")
    rows = confirm.checked_rows(data)
    for row in rows:
        row["prompt"] = row["prompt"].removesuffix(confirm.SUFFIX) + EXACT
    return "".join(suite.canonical(row) + "\n" for row in rows).encode()


def metadata(data: bytes) -> dict:
    return {"panel_sha256": suite.digest(data), "parent_sha256": SHA, "n": confirm.HOLDOUT,
            "version": VERSION, "suffix": EXACT, "source_sha256": suite.digest(read_lf(Path(__file__))),
            "math_sha256": suite.digest(read_lf(Path(confirm.__file__))),
            "suite_sha256": suite.digest(read_lf(Path(suite.__file__)))}


def _load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=suite.unique_object)


def compare(root, original_data: bytes) -> dict:
    updated = rewrite(original_data)
    manifest = metadata(updated)
    new_items = [json.loads(line) for line in updated.splitlines()]
    stages, counts, conditions, change = {}, {}, {}, {}
    for stage in STAGES:
        folder = root / f"{VERSION}-{stage}-r1"
        old = root / f"halo-math-v1-{stage}-r1"
        summary, job = _load(folder / "summary.json"), _load(folder / "job.json")
        data = read_lf(folder / "results.jsonl")
        before = _load(old / "summary.json")
        if (_load(folder / "manifest.json") != manifest or summary["panel_sha256"] != manifest["panel_sha256"]
                or job["panel_sha256"] != manifest["panel_sha256"] or job["variant"] != stage
                or suite.digest(data) != job["results_sha256"] or summary["model"] != CHECKPOINTS[stage]
                or summary["version"] != VERSION or before["panel_sha256"] != SHA
                or any(summary[k] != before[k] for k in CONDITIONS)):
            raise ValueError(f"Mismatched prompt intervention at {stage}")
        settings = {k: summary[k] for k in CONDITIONS}
        if conditions and settings != conditions:
            raise ValueError("Checkpoint runs used different decoding settings")
        conditions = settings
        records = list(map(json.loads, data.splitlines()))
        counts[stage] = confirm.summarize(records)
        if any(summary[k] != v for k, v in counts[stage].items()):
            raise ValueError("Summary mismatch")
        previous = {}
        scored = {}
        archived = read_lf(old / "results.jsonl")
        if suite.digest(archived) != _load(old / "job.json")["results_sha256"]:
            raise ValueError("Parent response digest mismatch")
        prior_records = map(json.loads, archived.splitlines())
        for row, task, old_row, old_task in zip(
            records, new_items, prior_records, confirm.checked_rows(original_data), strict=True
        ):
            key = task["id"]
            if (row["id"] != key or old_row["id"] != key or old_task["id"] != key
                    or row["prompt_sha256"] == old_row["prompt_sha256"]
                    or row["truncated"] != (row["generated_tokens"] == confirm.LIMIT)
                    or any(row[k] != v for k, v in confirm.grade(task, row["output"], row["truncated"]).items())
                    or any(old_row[k] != v for k, v in confirm.grade(
                        old_task, old_row["output"], old_row["truncated"]).items())):
                raise ValueError("Invalid item or scoring mismatch")
            scored[key] = row
            previous[key] = old_row
        stages[stage] = scored
        change[stage] = pair(previous, scored, sorted(scored), independent=True)
    a, b = [stages[name] for name in STAGES]
    if any(a[k]["prompt_sha256"] != b[k]["prompt_sha256"] for k in a):
        raise ValueError("Rendered prompts differ")
    return {"panel_sha256": manifest["panel_sha256"], "parent_sha256": SHA, "by_stage": counts,
            "original_to_merged": pair(a, b, sorted(a), independent=True), "prompt_effect": change,
            "scope": "Post hoc on the same questions with a more explicit prompt. Strict grade unchanged."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Use a new output directory outside the repository")
    if args.prepare_only:
        data = rewrite(confirm.panel_bytes())
    else:
        if not args.panel or not args.model or not args.tokenizer:
            parser.error("Missing panel or model or tokenizer")
        data = read_lf(args.panel)
        if _load(args.panel.with_name("manifest.json")) != metadata(data):
            raise ValueError("Changed panel or evaluator")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != confirm.HOLDOUT or not all(row["prompt"].endswith(EXACT) for row in rows):
        raise ValueError("Wrong panel")
    args.output.mkdir(parents=True)
    (args.output / "manifest.json").write_text(suite.canonical(metadata(data)) + "\n", encoding="utf-8")
    if args.prepare_only:
        (args.output / "panel.jsonl").write_bytes(data)
        return
    summary = confirm.evaluate(rows, args.model, args.tokenizer, args.output)
    summary.update({"version": VERSION, "panel_sha256": suite.digest(data)})
    (args.output / "summary.json").write_text(suite.canonical(summary) + "\n", encoding="utf-8")
    sys.stdout.write("FORMAT_SUMMARY " + suite.canonical(summary) + "\n")


if __name__ == "__main__":
    main()
