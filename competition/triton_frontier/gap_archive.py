"""Check the recorded input identities and expand per-source verdicts back to all draws."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import gap_panel as panel
from .modal_gap_recheck import request_bank
from .modal_gap_score import PANEL_SHA, PATH, records, sources, validate

REPEATS = ("retest1", "retest2")


def reward(v):
    validate(v)
    if v["gate"] != "triton-v2-cudagraph" or v["benchmark_baseline"] != "compiled":
        raise ValueError("Unexpected verifier")
    return 0.25 + 0.75 * min(1.0, max(0.0, math.log2(v["geom_speedup"]))) if v["all_pass"] else 0.0


def read(path: Path):
    return json.loads(path.read_bytes())


def _single(root, device, i):
    record = read(root / device / f"{i:03d}.json")
    if (record["panel"] != PANEL_SHA or record["id"] != i or not record["call"] or not record["revision"]
            or record["device"] != ("CPU" if device in {"cpu", "stress"} else "NVIDIA H200")):
        raise ValueError(f"Artifact mismatch {device}, {i}")
    return record


def _recheck(root, name, item, draw):
    bank = request_bank(item, draw, name, root)
    task = item["task"]
    if name == "prefix":
        task = {"device": "cuda", "benchmarks": [], "tests": [{**task["tests"][1], "rows": 4}]}
    report = _single(root, name, item["id"])
    if (report["purpose"] != name or report["task"] != task or set(report["outcomes"]) != set(bank)
            or report["elapsed"] <= 0):
        raise ValueError("Invalid confirmation run")
    return report["outcomes"]


def collect(root=PATH, *, prefix=True, repeats=True):
    if panel.panel_sha() != PANEL_SHA:
        raise ValueError("Changed panel")
    inputs = read(root / "input-prefixes.json")
    if inputs["panel"] != PANEL_SHA or inputs["exact"] != [True] * panel.COUNT:
        raise ValueError("Full and abbreviated inputs differ")
    draws = records(root)
    groups = []
    for i in range(panel.COUNT):
        item, draw = panel.case(i), draws[i]
        bank = sources(item, draw)
        cpu, gpu = [_single(root, name, i) for name in ("cpu", "gpu")]
        if (cpu["probe"] != {**item["task"]["tests"][1], "rows": 4}
                or any(set(r["groups"]) != set(bank) or r["repeat"] != 0 for r in (cpu, gpu))):
            raise ValueError("Missing group or wrong probe")
        extra = {}
        if repeats and item["split"] == "test":
            extra = {k: _recheck(root, k, item, draw) for k in REPEATS}
        if (root / "train_ties" / f"{i:03d}.json").exists():
            extra["train_ties"] = _recheck(root, "train_ties", item, draw)
        mini = {}
        if prefix and request_bank(item, draw, "prefix", root):
            mini = _recheck(root, "prefix", item, draw)
        for k, src in bank.items():
            ids = [panel._sha(s) for s in src]
            c, g = cpu["groups"][k], gpu["groups"][k]
            if any(set(r["outcomes"]) != set(ids) or r["elapsed"] <= 0 for r in (c, g)):
                raise ValueError("Unknown or missing kernel")
            cr, gr = [r["outcomes"] for r in (c, g)]
            for x in ids:
                if (cr[x]["mode"] != "triton-interpreter-v2" or type(cr[x]["passed"]) is not bool
                        or (cr[x]["passed"] and (cr[x]["error"] or not cr[x]["interpreted_launches"]))):
                    raise ValueError("Unscorable CPU label")
            errors = []
            for x in ids:
                if cr[x]["passed"] == gr[x]["all_pass"]:
                    errors.append(None)
                    continue
                reason = "not_replayed"
                if prefix:
                    v = mini[x]
                    if v["n_tests"] != 1 or v["all_pass"] != (v["n_pass"] == 1):
                        raise ValueError("Invalid four-row replay")
                    if cr[x]["error"]:
                        reason = "interpreter_error"
                    elif v["error"] or v["test_errors"] or not v["triton_launches"]:
                        reason = "cuda_probe_error"
                    elif v["all_pass"] != cr[x]["passed"]:
                        reason = "same_input_disagreement"
                    elif gr[x]["error"] or gr[x]["test_errors"]:
                        reason = "larger_gpu_execution_error"
                    else:
                        reason = "coverage"
                errors.append(reason)
            groups.append({
                "name": f"{item['name']}/{k}", "family": item["family"], "kind": k,
                "metadata": {field: item[field] for field in ("id", "rows", "cols", "split")},
                "sources": ids, "cpu_rewards": [0.25 if cr[x]["passed"] else 0.0 for x in ids],
                "gpu_rewards": [reward(gr[x]) for x in ids], "cpu_s": c["elapsed"], "gpu_s": g["elapsed"],
                "diagnosis": errors, "repeats": {j: [reward(v[x]) for x in ids] for j, v in extra.items()},
            })
    return groups
