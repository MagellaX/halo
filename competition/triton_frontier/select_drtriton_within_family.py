"""Freeze within-operator transfer cases without training on the same program AST."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fused_structure(source: str) -> str:
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "fused_operator")
    return ast.dump(function, include_attributes=False)


def select(cases_root: Path, meta_summary: Path) -> dict:
    manifest_file = cases_root / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    meta_file = meta_summary
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    if meta["train"]["manifest_sha256"] != manifest_sha:
        raise ValueError("Meta preflight does not match this source manifest")
    bounded = set(meta["train"]["bounded_case_ids"])
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for case in manifest["cases"]:
        if case["case"] not in bounded:
            continue
        source = (cases_root / case["case"] / "reference.py").read_text(encoding="utf-8")
        if digest(source) != case["reference_sha256"]:
            raise ValueError("Changed reference: " + case["case"])
        structure = fused_structure(source)
        groups[case["operators"]][digest(structure)].append(case)
    selected = []
    excluded = set()
    for signature, structures in sorted(groups.items()):
        if len(structures) < 2:
            continue
        # Hold out one whole AST cluster per signature. Prefer a small cluster
        # so the remaining known-family training examples are not exhausted.
        structure_sha, cluster = min(structures.items(),
                                     key=lambda item: (len(item[1]), digest(item[0])))
        chosen = min(cluster, key=lambda row: digest("halo-within-family-v1:" + row["case"]))
        selected.append({"case": chosen["case"], "operators": signature,
                         "structure_sha256": structure_sha,
                         "prompt_sha256": chosen["prompt_sha256"],
                         "reference_sha256": chosen["reference_sha256"],
                         "cluster_size": len(cluster),
                         "training_sibling_structures": len(structures) - 1})
        excluded.update(row["case"] for row in cluster)
    return {"source_manifest_sha256": manifest_sha,
            "meta_summary_sha256": hashlib.sha256(meta_file.read_bytes()).hexdigest(),
            "rule": "one hash-fixed bounded task per repeated operator signature; exclude every training row with the same fused_operator AST",
            "selected_cases": selected,
            "excluded_from_training": sorted(excluded),
            "selected_count": len(selected),
            "excluded_count": len(excluded)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--meta", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = select(args.cases, args.meta)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    sys.stdout.write(json.dumps({"selected": result["selected_count"],
                                 "excluded": result["excluded_count"]},
                                sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
