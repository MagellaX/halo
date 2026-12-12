"""Regrade the independent GSM8K remainder and retain the original 96-item screen separately."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

from . import math_confirmation as confirm
from . import regression_suite as suite
from .analyze_regression import CHECKPOINTS, CONDITIONS, analyze, pair, read_lf

PANEL_ID = "halo-math-v1"
SHA = "e47a51d580cfb3daa9751ffaf547f2ef45daeec873713f1497a97ca020ae6686"


def decode(path):
    return json.loads(path.read_bytes(), object_pairs_hook=suite.unique_object)


def recheck(folder, name, panel, manifest=None, settings=None):
    records = [json.loads(line, object_pairs_hook=suite.unique_object)
               for line in read_lf(folder / "results.jsonl").splitlines()]
    scored = {}
    for row, task in zip(records, panel, strict=True):
        if any(row[key] != task[key] for key in ("id", "domain", "kind")):
            raise ValueError("Reordered observations")
        if row["domain"] != "math":
            continue
        if row["id"] in scored or not 0 <= row["generated_tokens"] <= confirm.LIMIT:
            raise ValueError("Duplicate response or invalid length")
        if row["truncated"] is not (row["generated_tokens"] == confirm.LIMIT):
            raise ValueError("Inconsistent finish state")
        checks = confirm.grade(task, row["output"], row["truncated"])
        if row["passed"] != checks["passed"] or (manifest and any(row[k] != v for k, v in checks.items())):
            raise ValueError("Grade changed")
        scored[row["id"]] = {**row, **checks}
    if manifest:
        if len(scored) != confirm.HOLDOUT:
            raise ValueError("Missing held-out math responses")
        job = decode(folder / "job.json")
        meta = decode(folder / "summary.json")
        expected = [
            "python3", "-u", "-m", "competition.triton_frontier.math_confirmation",
            "--model", f"/mnt/checkpoints/{CHECKPOINTS[name]}",
            "--tokenizer", f"/mnt/checkpoints/{CHECKPOINTS['original']}",
            "--panel", f"/mnt/checkpoints/{PANEL_ID}/panel.jsonl",
            "--output", f"/mnt/checkpoints/{folder.name}",
        ]
        if (decode(folder / "manifest.json") != manifest or meta["version"] != confirm.VERSION
                or meta["model"] != CHECKPOINTS[name] or meta["shards"] != 1 or meta["shard_index"] != 0
                or job["panel_sha256"] != SHA or meta["panel_sha256"] != SHA
                or job["variant"] != name or job["command"] != expected or job["device"] != meta["device"]
                or job["results_sha256"] != suite.digest(read_lf(folder / "results.jsonl"))
                or any(meta[k] != settings[k] for k in CONDITIONS if k != "limits")
                or meta["limits"] != {"math": settings["limits"]["math"]}
                or any(meta[k] != v for k, v in confirm.summarize(list(scored.values())).items())):
            raise ValueError("Mismatched math evidence")
    return scored


def compare(records):
    keys = sorted(records["original"])
    if any(sorted(rows) != keys for rows in records.values()):
        raise ValueError("Unmatched math item sets")
    for key in keys:
        if len({rows[key]["prompt_sha256"] for rows in records.values()}) != 1:
            raise ValueError("Mismatched rendered prompts")
    counts = {name: confirm.summarize(list(rows.values())) for name, rows in records.items()}
    pairs = {}
    for before, after in combinations(CHECKPOINTS, 2):
        stats = {}
        for criterion in ("passed", "alternate_passed"):
            a, b = [{k: {**row, "passed": row[criterion]} for k, row in records[name].items()}
                    for name in (before, after)]
            change = pair(a, b, keys, independent=True)
            stats[criterion] = {k: v for k, v in change.items() if not k.endswith("_ids")}
        # Report the effect of unequal truncation separately. This is a selected subset.
        completed = [k for k in keys if not records[before][k]["truncated"] and not records[after][k]["truncated"]]
        stats["both_finished"] = {"n": len(completed), **{
            stage: {field: sum(records[stage][k][field] for k in completed)
                    for field in ("passed", "alternate_passed")} for stage in (before, after)
        }}
        pairs[f"{before}_to_{after}"] = stats
    return {"by_stage": counts, "paired": pairs}


def report(root: Path, panels: Path) -> dict:
    original_path = panels / suite.VERSION / "panel.jsonl"
    first = analyze(root, original_path)
    screen = suite.checked_rows(read_lf(original_path))
    data = read_lf(panels / PANEL_ID / "panel.jsonl")
    if suite.digest(data) != SHA:
        raise ValueError("Confirmation panel digest changed")
    manifest = confirm.manifest_for(data)
    held_out = confirm.checked_rows(data)
    excluded = {r["id"] for r in screen if r["domain"] == "math"}
    if excluded != set(manifest["excluded_math_ids"]) or excluded & {r["id"] for r in held_out}:
        raise ValueError("Incorrect held-out IDs")
    screened, observed = {}, {}
    for stage in CHECKPOINTS:
        screened[stage] = recheck(root / f"{suite.VERSION}-{stage}-r1", stage, screen)
        observed[stage] = recheck(root / f"{PANEL_ID}-{stage}-r1", stage, held_out, manifest, first["conditions"])
    return {
        "confirmation_panel": SHA, "original_panel": suite.PANEL_SHA256,
        "exploratory_screen": compare(screened),
        "independent_remainder": compare(observed),
        "interpretation": "The first 96 examples suggested the delimiter hypothesis. Both rules were frozen "
                          "before testing the other 1223. The secondary rule permits one closing #### after the "
                          "number. All truncated answers fail. Descriptive paired tests do not establish equivalence.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--panels", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(args.root, args.panels), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
