"""Freeze a source-disjoint, resource-bounded DRTriton evaluation panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from competition.triton_frontier.drtriton_curriculum import (
    SEEDS,
    input_elements,
    op_signature,
    reference_source,
    sha,
)


def prepare(input_dir: Path, train_parquet: Path, train_manifest: Path,
            output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    train_rows = pd.read_parquet(train_parquet)
    all_train_sources = {sha(row["ground_truth"]) for row in train_rows["reward_model"]}
    selected_train = json.loads(train_manifest.read_text(encoding="utf-8"))
    train_signatures = {row["operators"] for row in selected_train["cases"]}
    candidates = []
    files = sorted(input_dir.glob("test_v4_*.parquet"))
    if len(files) != 4:
        raise RuntimeError("Expected all four pinned DRTriton test parquets")
    for file in files:
        for index, row in pd.read_parquet(file).iterrows():
            source = row["reward_model"]["ground_truth"]
            size = input_elements(source)
            if size is None:
                continue
            if sha(source) in all_train_sources:
                raise RuntimeError(f"Exact SFT source overlap: {file.name}/{index}")
            signature = op_signature(source)
            # The primary transfer score uses operator combinations absent from
            # the chosen SFT set. All eligible rows are frozen before any model run.
            if signature in train_signatures:
                continue
            candidates.append({"file": file.name, "index": int(index),
                               "source": source, "signature": signature,
                               "difficulty": int(row["reward_model"]["difficulty"]),
                               "max_elements": size[0], "total_elements": size[1]})
    if len(candidates) < 20:
        raise RuntimeError(f"Too few disjoint bounded cases: {len(candidates)}")
    output.mkdir(parents=True)
    manifest_rows = []
    for row in candidates:
        case = f"{row['file'].removesuffix('.parquet')}-{row['index']:03d}"
        directory = output / case
        directory.mkdir()
        prompt = ("Implement this PyTorch workload in Triton. Return one Python file with "
                  "@triton.jit kernels and custom_kernel(data). The data tuple contains "
                  "the tensors returned by get_inputs(). The wrapper may inspect tensor "
                  "metadata, allocate output tensors and launch Triton; compute tensor "
                  "values only in Triton. Return the same output list as fused_operator. "
                  "Support changed input values.\n\n" + row["source"])
        reference = reference_source(row["source"])
        task = {"device": "cuda", "tests": [{"seed": seed, "scale": scale}
                  for seed in SEEDS for scale in (1.0, 0.25)],
                "benchmarks": [{"seed": SEEDS[0], "scale": 1.0}]}
        contents = {"prompt.txt": prompt, "reference.py": reference,
                    "task.py": "from typing import Any\ninput_t = Any\noutput_t = Any\n",
                    "task.yml": json.dumps(task, sort_keys=True)}
        for name, text in contents.items():
            (directory / name).write_text(text, encoding="utf-8", newline="\r\n")
        manifest_rows.append({"case": case, "source_file": row["file"],
                              "source_index": row["index"],
                              "difficulty": row["difficulty"],
                              "operators": row["signature"],
                              "max_input_elements": row["max_elements"],
                              "total_input_elements": row["total_elements"],
                              "source_sha256": sha(row["source"]),
                              "prompt_sha256": sha(prompt),
                              "reference_sha256": sha(reference)})
    manifest = {"source": "siqi00/DRTriton-Data test_v4_*",
                "source_parquet_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                          for file in files},
                "train_parquet_sha256": hashlib.sha256(train_parquet.read_bytes()).hexdigest(),
                "train_manifest_sha256": hashlib.sha256(train_manifest.read_bytes()).hexdigest(),
                "selection": "all resource-bounded test rows with operator signature absent from chosen SFT set",
                "exact_source_overlap_with_all_sft": 0,
                "cases": manifest_rows}
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                          encoding="utf-8", newline="\r\n")
    return {"frozen_cases": len(manifest_rows),
            "difficulty": {str(level): sum(row["difficulty"] == level for row in manifest_rows)
                           for level in range(3)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--train-parquet", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(prepare(args.input_dir, args.train_parquet,
                                        args.train_manifest, args.output), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
