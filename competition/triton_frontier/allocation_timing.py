"""Compare pipeline timing on paired allocation runs and historical failure-panel controls."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import PurePosixPath

from . import allocation_report as study
from . import failure_report as prior
from .allocation_signal import _validate_assignment, parse_seeds
from .coverage_report import STEPS, _read, _seconds
from .failure_timing import measure, union_ns


def _snapshot_hashes(doc, arm, seed):
    manifest = doc["manifest"]
    if manifest["save_every"] != 12 or manifest["config"]["save_steps"] != 12:
        raise ValueError(f"Unexpected snapshot schedule at {arm}-{seed}")
    adapter = PurePosixPath(study.checkpoint(arm, seed)).parent
    hashes = {}
    for step in ("12", str(STEPS)):
        snapshot = doc["snapshots"][step]
        if (
            snapshot["path"] != str(adapter / f"checkpoint-{step}")
            or not re.fullmatch("[0-9a-f]{64}", snapshot["sha256"])
            or any(snapshot["files"].get(name, 0) <= 0 for name in ("adapter_model.safetensors", "trainer_state.json"))
        ):
            raise ValueError(f"Incomplete snapshot metadata at {arm}-{seed}/{step}")
        hashes[step] = snapshot["sha256"]
    return hashes


def _overlaps(row):
    """Intersect unions of host intervals, counting simultaneous verifier calls or requests once."""
    waves = [g["pipeline"] for g in row["groups"]]
    cpu = [w["cpu_ns"] for w in waves if "cpu_ns" in w]
    gpu = [w["gpu_ns"] for w in waves if "gpu_ns" in w]
    requests = [span for w in waves for span in w["requests_ns"]]
    checks = cpu + gpu
    if len(gpu) == 2 and gpu[0][1] > gpu[1][0]:
        raise ValueError("Overlapping sessions on the single verifier GPU")
    parallel = union_ns(cpu) + union_ns(gpu) - union_ns(checks)
    live = union_ns(checks) + union_ns(requests) - union_ns(checks + requests)
    return {
        "cpu_gpu_overlap_s": parallel * 1e-9,
        "cpu_gpu_overlap_steps": int(parallel > 0),
        "verifier_request_overlap_s": live * 1e-9,
        "verifier_request_overlap_steps": int(live > 0),
    }


def _timing(doc, arm, seed):
    result = doc["result"]
    lost = {key for key in ("wall_s", "modal_wall_s") if result[key] is None}
    allowed = {("center", 841): {"wall_s", "modal_wall_s"}, ("center", 842): {"modal_wall_s"}}
    if lost and (
        not lost <= allowed.get((arm, seed), set()) or not isinstance(doc.get("recovery"), dict) or not doc["recovery"]
    ):
        raise ValueError(f"Undocumented missing timing at {arm}-{seed}")
    if arm in study.ARMS:
        study._train(doc, arm, seed)
        for row in doc["trace"]:
            for g in row["groups"]:
                _validate_assignment(g, seed)
        # The legacy reader expects the old checkpoint namespace and adds durations through Counter.update.
        # Carry missing values as NaN only through that numeric operation, then restore the original fields.
        adapted = {**result, "checkpoint": prior.checkpoint(arm, seed), **dict.fromkeys(lost, math.nan)}
        doc = {**doc, "result": adapted}
    totals, order = measure(doc, arm, seed)
    for row in doc["trace"]:
        totals.update(_overlaps(row))
    trainer, server = result["wall_s"], result["modal_wall_s"]
    totals["trainer_s"], totals["server_through_summary_s"] = trainer, server
    pipeline = totals["rollout_through_checks_s"]
    if trainer is not None and _seconds(trainer) < pipeline:
        raise ValueError(f"Trainer time shorter than pipeline at {arm}-{seed}")
    if server is not None and _seconds(server) < (trainer if trainer is not None else pipeline):
        raise ValueError(f"Inconsistent server time at {arm}-{seed}")
    totals["trainer_outside_pipeline_s"] = trainer - pipeline if trainer is not None else None
    for key in ("cpu_checks", "gpu_checks", "cpu_s", "gpu_s"):
        totals.setdefault(key, 0)
    return totals, order


def _compare(left, right):
    metrics = (
        "trainer_s",
        "server_through_summary_s",
        "rollout_s",
        "post_generation_tail_s",
        "rollout_through_checks_s",
        "verifier_union_s",
        "full_sessions",
        "full_calls",
        "tokens",
    )
    delta, ratio = {}, {}
    for key in metrics:
        a, b = left[key], right[key]
        delta[key] = a - b if a is not None and b is not None else None
        ratio[key] = a / b if a is not None and b else None
    return {"delta": delta, "ratio": ratio}


def build(seeds, root=study.ROOT, archive=prior.ROOT):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(study.SEEDS):
        raise ValueError("Expected a nonempty subset of registered seeds")
    runs, snapshots = {}, {}
    totals = {arm: Counter() for arm in (*prior.ARMS, *study.ARMS)}
    for seed in seeds:
        reference = None
        for arm in totals:
            key = f"{arm}-{seed}"
            folder = root if arm in study.ARMS else archive
            doc = _read(folder / f"train-{key}.json")
            stats, order = _timing(doc, arm, seed)
            contract = order, study._contract(doc["manifest"])
            if arm == "full":
                reference = contract
            elif contract != reference:
                raise ValueError(f"Unmatched prompts or settings versus historical full at {key}")
            if arm in study.ARMS:
                snapshots[key] = _snapshot_hashes(doc, arm, seed)
            runs[key] = stats
            for metric, value in stats.items():
                previous = totals[arm][metric]
                totals[arm][metric] = previous + value if previous is not None and value is not None else None
    pairs = [(arm, ref) for arm in study.ARMS for ref in prior.ARMS] + [("center", "uniform")]
    comparisons = {}
    for arm, ref in pairs:
        comparisons[f"{arm}_vs_{ref}"] = {
            "pooled": _compare(totals[arm], totals[ref]),
            "by_seed": {str(s): _compare(runs[f"{arm}-{s}"], runs[f"{ref}-{s}"]) for s in seeds},
        }
    return {
        "seeds": list(seeds),
        "runs": runs,
        "totals": totals,
        "comparisons": comparisons,
        "snapshots": snapshots,
        "historical_arms": list(prior.ARMS),
        "unavailable": {
            key: [name for name, value in run.items() if value is None]
            for key, run in runs.items()
            if None in run.values()
        },
        "notes": [
            "Historical arms saved only at step 24. Allocation arms also saved at step 12.",
            "Snapshots show recorded adapter SHA-256 values. This report checks metadata only.",
            "Overlap uses host intervals around checks and live generation requests. Concurrent intervals "
            "count once in verifier_request_overlap_s. These measurements do not isolate causal time savings.",
            "Trainer time includes rollout through checks, updates and saves. Server time ends at the summary "
            "before teardown. Neither duration measures billed app usage.",
            "Durations lost during interruption are null. A missing duration also leaves its derived metrics, "
            "pooled total and affected comparisons null. Recorded trace intervals remain available.",
            "Deltas subtract the second arm. Ratios divide by it, with null for a zero denominator.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, study.SEEDS)))
    seeds = parse_seeds(parser.parse_args().seeds)
    report = build(seeds)
    path = study.ROOT / f"times-{'-'.join(map(str, seeds))}.json"
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    sys.stdout.write(f"{path}\n")


if __name__ == "__main__":
    main()
