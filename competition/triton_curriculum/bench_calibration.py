"""Replay identical saved kernels to calibrate the CUDA-graph speed gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from competition.triton_gate.verifier import run_triton_verifier
from halo.environments.sandbox.factory import build_sandbox

GROUP_INDICES = (0, 3, 7, 10, 15, 20, 29, 35)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Speed calibration requires a cloud CUDA GPU")
    rows = [json.loads(line) for line in (args.screen / "records.jsonl").read_text().splitlines()]
    if len(rows) != 40 or any(len({s["source_sha256"] for s in row["siblings"]}) != 1 for row in rows):
        raise RuntimeError("Expected the frozen same-source curriculum screen")
    args.output.mkdir(parents=True, exist_ok=False)
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    started = time.perf_counter()
    records = []
    with (args.output / "records.jsonl").open("w", encoding="utf-8") as stream:
        for index in GROUP_INDICES:
            row = rows[index]
            directory = args.screen / "panel" / row["case"]
            source = row["siblings"][0]["source"]
            digest = hashlib.sha256(source.encode()).hexdigest()
            if digest != row["siblings"][0]["source_sha256"]:
                raise RuntimeError("Saved source hash mismatch")
            trials = []
            for _ in range(4):
                verdict, elapsed = run_triton_verifier(
                    sandbox, submission=source,
                    task_py=(directory / "task.py").read_text(encoding="utf-8"),
                    task_yml=(directory / "task.yml").read_text(encoding="utf-8"),
                    reference_src=(directory / "reference.py").read_text(encoding="utf-8"),
                    timeout=120.0,
                )
                trials.append({"verdict": verdict, "verifier_s": elapsed})
            speeds = [trial["verdict"].get("geom_speedup") for trial in trials]
            if any(not trial["verdict"].get("all_pass") or speed is None for trial, speed in zip(trials, speeds, strict=True)):
                raise RuntimeError(f"CUDA-graph calibration failed for {row['case']}")
            item = {"case": row["case"], "source_sha256": digest,
                    "old_speedups": [s["verdict"]["geom_speedup"] for s in row["siblings"]],
                    "new_speedups": speeds,
                    "old_range": max(s["verdict"]["geom_speedup"] for s in row["siblings"]) - min(s["verdict"]["geom_speedup"] for s in row["siblings"]),
                    "new_range": max(speeds) - min(speeds), "trials": trials}
            records.append(item)
            stream.write(json.dumps(item, sort_keys=True) + "\n")
            stream.flush()
            sys.stdout.write("TRITON_BENCH_CAL_GROUP " + json.dumps({
                "case": row["case"], "old_range": item["old_range"], "new_range": item["new_range"],
            }, sort_keys=True) + "\n")
            sys.stdout.flush()
    summary = {"groups": len(records), "same_source_repeats": 4,
               "old_range_median": statistics.median(item["old_range"] for item in records),
               "new_range_median": statistics.median(item["new_range"] for item in records),
               "new_range_max": max(item["new_range"] for item in records),
               "wall_s": time.perf_counter() - started}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("TRITON_BENCH_CAL_SUMMARY " + json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
