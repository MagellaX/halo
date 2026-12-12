"""Independently check the prompt intervention and CRUXEval output-prediction runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

from . import math_example as example
from . import math_format_control as fmt
from . import python_output as py
from .analyze_regression import CHECKPOINTS, CONDITIONS, pair, read_lf
from .regression_suite import digest, unique_object

ROOT = Path(__file__).resolve().parent / "results"


def load(data):
    return json.loads(data, object_pairs_hook=unique_object)


def compare_python(root, data):
    tasks = py.panel(data)
    conditions, records, stages = {}, {}, {}
    for name, model in CHECKPOINTS.items():
        folder = root / f"{py.VERSION}-{name}-r1"
        job, summary, manifest = (load((folder / f"{kind}.json").read_bytes())
                                  for kind in ("job", "summary", "manifest"))
        raw = read_lf(folder / "results.jsonl")
        expected = ["python3", "-u", "-m", "competition.triton_frontier.python_output",
                    "--model", f"/mnt/checkpoints/{model}", "--tokenizer", f"/mnt/checkpoints/{CHECKPOINTS['original']}",
                    "--panel", f"/mnt/checkpoints/{py.VERSION}/panel.jsonl", "--output", f"/mnt/checkpoints/{folder.name}"]
        if (manifest != py.manifest() or summary["panel_sha256"] != py.SHA or job["panel_sha256"] != py.SHA
                or job["command"] != expected or job["variant"] != name or summary["model"] != model
                or summary["version"] != py.VERSION or summary["sampling"] != "greedy"
                or summary["device"] != job["device"] or job["device"] != "NVIDIA H200"
                or summary["tokenizer"] != CHECKPOINTS["original"] or summary["limits"] != {"python": py.LIMIT}
                or summary["batch_size"] != py.BATCH or job["results_sha256"] != digest(raw)):
            raise ValueError(f"Python protocol mismatch at {name}")
        current = {field: summary[field] for field in CONDITIONS}
        if conditions and conditions != current:
            raise ValueError("Decoding settings changed across stages")
        conditions = current
        rows = list(map(load, raw.splitlines()))
        counts = py.summarize(rows)
        if any(summary[k] != v for k, v in counts.items()):
            raise ValueError("Recorded Python summary disagrees")
        records[name] = {}
        for row, task in zip(rows, tasks, strict=True):
            k = row["id"]
            grades = py.grade(task, row["output"], row["truncated"])
            if (k != task["id"] or not 0 <= row["generated_tokens"] <= py.LIMIT
                    or row["truncated"] != (row["generated_tokens"] == py.LIMIT)
                    or any(row[key] is not result for key, result in grades.items())
                    or not re.fullmatch("[0-9a-f]{64}", row["prompt_sha256"])
                    or (name != "original" and row["prompt_sha256"] != records["original"][k]["prompt_sha256"])):
                raise ValueError(f"Response mismatch at {name}/{k}")
            records[name][k] = row
        stages[name] = {**counts, "call_id": job["call_id"], "sha256": job["results_sha256"]}
    if len({item["call_id"] for item in stages.values()}) != len(stages):
        raise ValueError("Repeated cloud call")
    comparisons = {}
    for a, b in combinations(CHECKPOINTS, 2):
        comparisons[f"{a}_to_{b}"] = pair(records[a], records[b], sorted(records[a]), independent=False)
    return {"stages": stages, "panel_sha256": py.SHA, "conditions": conditions, "comparisons": comparisons,
            "scope": "CRUXEval-O questions with a direct prompt and typed literal grader. No code execution. "
                     "Exposure during pretraining is unknown. This measures Python reading, not synthesis."}


def compare_format(root, data):
    result = fmt.compare(root, data)
    result["attribution"] = {}
    for version in ("halo-math-v1", fmt.VERSION):
        a, b = [list(map(load, read_lf(root / f"{version}-{s}-r1" / "results.jsonl").splitlines()))
                for s in fmt.STAGES]
        losses = [y for x, y in zip(a, b, strict=True) if x["passed"] and not y["passed"]]
        exact = {}
        for s, rows in zip(fmt.STAGES, (a, b), strict=True):
            exact[s] = sum(r["passed"] and bool(re.match(r"^#### [+-]?\d", r["output"].strip().split("\n")[-1]))
                           for r in rows)
        result["attribution"][version] = {
            "strict_losses": len(losses),
            "recovered_with_closing_delimiter": sum(r["alternate_passed"] for r in losses),
            "truncated": sum(r["truncated"] for r in losses),
            "other": sum(not r["truncated"] and not r["alternate_passed"] for r in losses),
            "strict_correct_one_space": exact,
        }
    return result


def compare_example(root, data):
    updated = example.rewrite(data)
    manifest = example.metadata(updated)
    tasks = list(map(load, updated.splitlines()))
    stages, counts, settings, effect = {}, {}, {}, {}
    for name, model in CHECKPOINTS.items():
        folder = root / f"{example.VERSION}-{name}-r1"
        old = root / f"halo-math-v1-{name}-r1"
        job, summary, recorded = (load((folder / f"{kind}.json").read_bytes())
                                  for kind in ("job", "summary", "manifest"))
        raw, parent = read_lf(folder / "results.jsonl"), read_lf(old / "results.jsonl")
        before = load((old / "summary.json").read_bytes())
        expected = ["python3", "-u", "-m", "competition.triton_frontier.math_example",
                    "--model", f"/mnt/checkpoints/{model}", "--tokenizer", f"/mnt/checkpoints/{CHECKPOINTS['original']}",
                    "--panel", f"/mnt/checkpoints/{example.VERSION}/panel.jsonl",
                    "--output", f"/mnt/checkpoints/{folder.name}"]
        if (manifest != recorded or summary["panel_sha256"] != manifest["panel_sha256"]
                or job["panel_sha256"] != manifest["panel_sha256"] or summary["version"] != example.VERSION
                or before["panel_sha256"] != example.SHA or summary["model"] != model or job["command"] != expected
                or job["device"] != "NVIDIA H200" or job["device"] != summary["device"] or job["variant"] != name
                or job["results_sha256"] != digest(raw) or any(summary[k] != before[k] for k in CONDITIONS)
                or load((old / "job.json").read_bytes())["results_sha256"] != digest(parent)):
            raise ValueError("Example protocol changed")
        current = {k: summary[k] for k in CONDITIONS}
        if settings and settings != current:
            raise ValueError("Mismatched generation")
        settings = current
        stages[name], previous = {}, {}
        for row, old_row, task in zip(map(load, raw.splitlines()), map(load, parent.splitlines()), tasks, strict=True):
            k = task["id"]
            if (row["id"] != k or old_row["id"] != k or row["prompt_sha256"] == old_row["prompt_sha256"]
                    or row["truncated"] != (row["generated_tokens"] == example.confirm.LIMIT)
                    or any(v != output[key] for output in (row, old_row)
                           for key, v in example.confirm.grade(task, output["output"], output["truncated"]).items())
                    or (name != "original" and row["prompt_sha256"] != stages["original"][k]["prompt_sha256"])):
                raise ValueError("Item mismatch")
            stages[name][k] = row
            previous[k] = old_row
        effect[name] = pair(previous, stages[name], sorted(previous), independent=False)
        rows = list(stages[name].values())
        counts[name] = example.confirm.summarize(rows)
        if any(summary[k] != v for k, v in counts[name].items()):
            raise ValueError("Summary disagrees with new grades")
        counts[name]["example_as_answer"] = sum(bool(re.fullmatch(
            r"####\s*12,?345(?:\.0+)?", row["output"].strip().split("\n")[-1].strip()
        )) for row in rows)
    return {"panel_sha256": manifest["panel_sha256"], "parent_sha256": example.SHA,
            "by_stage": counts, "prompt_effect": effect, "comparisons": {
                f"{a}_to_{b}": pair(stages[a], stages[b], sorted(stages[a]), independent=False)
                for a, b in combinations(CHECKPOINTS, 2)},
            "scope": "Exploratory literal example on the same questions. Original strict grader unchanged."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--task", choices=("python", "format", "example"), required=True)
    args = parser.parse_args()
    if args.task == "python":
        result = compare_python(args.root, (args.panels / py.VERSION / "panel.jsonl").read_bytes())
    else:
        compare = compare_format if args.task == "format" else compare_example
        result = compare(args.root, read_lf(args.panels / "halo-math-v1" / "panel.jsonl"))
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
