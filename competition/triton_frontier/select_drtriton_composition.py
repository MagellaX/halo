"""Freeze bounded multioperator transfer cases before the larger SFT run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from competition.triton_frontier.select_drtriton_within_family import digest, fused_structure


def select(cases_root: Path, meta_summary: Path, within_selection: Path) -> dict:
    manifest_file = cases_root / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    meta = json.loads(meta_summary.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    if meta["train"]["manifest_sha256"] != manifest_sha:
        raise ValueError("Meta preflight does not match the source manifest")
    within = json.loads(within_selection.read_text(encoding="utf-8"))
    if within["source_manifest_sha256"] != manifest_sha:
        raise ValueError("Within-family selection does not match the source manifest")
    bounded = set(meta["train"]["bounded_case_ids"])
    prior_excluded = set(within["excluded_from_training"])
    structure_groups: dict[str, list[dict]] = defaultdict(list)
    for case in manifest["cases"]:
        source = (cases_root / case["case"] / "reference.py").read_text(encoding="utf-8")
        if digest(source) != case["reference_sha256"]:
            raise ValueError("Changed reference: " + case["case"])
        structure_groups[digest(fused_structure(source))].append(case)
    candidates = [case for case in manifest["cases"]
                  if case["case"] in bounded and case["case"] not in prior_excluded
                  and case["difficulty"] in {1, 2}]
    candidates.sort(key=lambda case: digest("halo-composition-v1:" + case["case"]))
    selected = []
    excluded = set()
    levels = Counter()
    for case in candidates:
        level = case["difficulty"]
        if levels[level] >= {1: 8, 2: 4}[level]:
            continue
        structure = digest(fused_structure(
            (cases_root / case["case"] / "reference.py").read_text(encoding="utf-8")))
        cluster = structure_groups[structure]
        if any(row["case"] in excluded for row in cluster):
            continue
        ops = case["operators"].split("+")
        if len(ops) < 2:
            continue
        # Every constituent operator must remain represented in the training pool.
        blocked = prior_excluded | excluded | {row["case"] for row in cluster}
        remaining = [row for row in manifest["cases"] if row["case"] in bounded
                     and row["case"] not in blocked]
        if any(not any(op in row["operators"].split("+") for row in remaining)
               for op in ops):
            continue
        selected.append({"case": case["case"], "operators": case["operators"],
                         "difficulty": level, "structure_sha256": structure,
                         "cluster_size": len(cluster),
                         "prompt_sha256": case["prompt_sha256"],
                         "reference_sha256": case["reference_sha256"]})
        excluded.update(row["case"] for row in cluster)
        levels[level] += 1
    if levels != {1: 8, 2: 4}:
        raise RuntimeError(f"Too few compositional transfer cases: {dict(levels)}")
    blocked = prior_excluded | excluded
    remaining = [row for row in manifest["cases"] if row["case"] in bounded
                 and row["case"] not in blocked]
    if any(not any(op in row["operators"].split("+") for row in remaining)
           for case in selected for op in case["operators"].split("+")):
        raise RuntimeError("A held-out primitive has no remaining training example")
    return {"source_manifest_sha256": manifest_sha,
            "meta_summary_sha256": hashlib.sha256(meta_summary.read_bytes()).hexdigest(),
            "within_selection_sha256": hashlib.sha256(within_selection.read_bytes()).hexdigest(),
            "rule": "eight difficulty-1 and four difficulty-2 hash-selected bounded composite tasks; hold out every matching fused_operator AST; each primitive remains in training",
            "selected_cases": selected,
            "excluded_from_training": sorted(excluded),
            "selected_count": len(selected), "excluded_count": len(excluded),
            "difficulty": dict(levels)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--within", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = select(args.cases, args.meta, args.within)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    sys.stdout.write(json.dumps({"selected": result["selected_count"],
                                 "excluded": result["excluded_count"]}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
