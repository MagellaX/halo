"""Describe matched rollout prefixes and incomplete label coverage after the allocation jobs stopped."""

from __future__ import annotations

import json
import sys
from collections import Counter
from functools import cache
from pathlib import PurePosixPath

import numpy as np

from competition.audited_group_math import group_advantage

from . import allocation_report as study
from . import failure_data as training
from . import failure_report as prior
from . import modal_failure_replay as replay
from .allocation_signal import _validate_assignment
from .allocation_timing import _overlaps
from .coverage_report import STEPS, _passed, _read, _sha
from .failure_timing import step_metrics

ROOT = study.ROOT / "interrupted"
PAIRED_SEEDS = (842, 843)


def _read_prefix(root, arm, seed, reference):
    folder = root / f"{arm}-{seed}"
    manifest = _read(folder / "run_manifest.json")
    trace = (folder / "trace.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in trace.splitlines()]
    if (
        (manifest["arm"], manifest["seed"], manifest["steps"], manifest["turns"]) != (arm, seed, STEPS, 1)
        or not manifest["source_sha"]
        or manifest["model"] != reference["model"]
        or manifest["reward_objective"] != "coverage"
        or manifest["save_every"] != 12
        or manifest["config"]["save_steps"] != 12
        or manifest["config"]["output_dir"] != str(PurePosixPath(study.checkpoint(arm, seed)).parent)
        or study._contract(manifest) != study._contract(reference)
        or not 0 < len(rows) <= STEPS
    ):
        raise ValueError(f"Unexpected run metadata or trace length at {arm}-{seed}")
    return rows, {"revision": manifest["source_sha"], "trace_sha256_lf": _sha(trace), "rows": len(rows)}


@cache
def _bank(i):
    # Fresh independent GPU replays only. No cross-arm reuse of online training labels.
    return replay._cache(i)


def _signal(g, i, seed, disagreements):
    _validate_assignment(g, seed)
    if g["degenerate"]:
        return {}
    hashes, proxy = g["source_hashes"], g["proxy"]
    probe_rows = proxy["results"]
    q = [r["passed"] for r in probe_rows]
    if (
        proxy["session_ok"] is not True
        or proxy["test"] != {**training.probe(training.case(i))[0], "rows": 4}
        or len(q) != 4
        or any(type(v) is not bool for v in q)
        or any(r["passed"] and (r["error"] or r["interpreted_launches"] <= 0) for r in probe_rows)
        or len(set(zip(hashes, q, strict=True))) != g["unique_sources"]
    ):
        raise ValueError(f"Invalid CPU probe at {g['case']}")
    bank = _bank(i)
    origins = [bank[h][0] if h in bank else None for h in hashes]
    cached = [_passed(bank[h][1]) if h in bank else None for h in hashes]
    known = sum(x is not None for x in cached)
    if g["audited"]:
        outcomes = {h: v["verdict"] for h, v in zip(hashes, g["full"], strict=True)}
        replay._check_verdicts(outcomes)
        replay._metrics(i, {**g, "arm": "audit"}, outcomes)
        y = [_passed(outcomes[h]) for h in hashes]
        if any(c is not None and c != v for c, v in zip(cached, y, strict=True)):
            raise ValueError(f"GPU training label conflicts with replay at {g['case']}")
    else:
        y = cached
        if len(g["corrected_advantage"]) != 4 or not np.allclose(
            group_advantage(q, 0.01), g["corrected_advantage"], atol=1e-9, rtol=0
        ):
            raise ValueError(f"Incorrect unaudited advantage at {g['case']}")
    false_accepts = sum(a and b is False for a, b in zip(q, y, strict=True))
    false_rejects = sum(not a and b is True for a, b in zip(q, y, strict=True))
    # A mixed binary vector uniquely determines its normalized ranking. Two constant vectors both tie.
    wrong = bool(false_accepts + false_rejects)
    changed = wrong if len(set(q)) > 1 else len(set(y) - {None}) > 1
    unresolved = not changed and None in y
    if wrong:
        disagreements.append(
            {
                "arm": g["arm"],
                "seed": seed,
                "case": g["case"],
                "step": g["step"],
                "group": g["group"],
                "audited": g["audited"],
                "proxy": q,
                "known_gpu": y,
                "failure_replay_seeds": origins,
                "preference_changed": None if unresolved else changed,
            }
        )
    scope = "audited" if g["audited"] else "skipped"
    return {
        f"{scope}_groups": 1,
        f"{scope}_draws": 4,
        f"{scope}_cached_draws": known,
        f"{scope}_cached_complete_groups": int(known == 4),
        f"{scope}_known_false_accepts": false_accepts,
        f"{scope}_known_false_rejects": false_rejects,
        f"{scope}_known_wrong_groups": int(wrong),
        f"{scope}_changed_preferences": int(changed),
        f"{scope}_unresolved_preferences": int(unresolved),
        "unknown_gpu_draws": y.count(None),
    }


def _rows(rows, arm, seed, order, cases, disagreements):
    previous = 0
    metrics = []
    for step, row in enumerate(rows):
        if row["step"] != step or row["arm"] != arm or len(row["groups"]) != 2:
            raise ValueError(f"Missing or mismatched row at {arm}-{seed}/{step}")
        if row["groups"][0]["pipeline"]["wave_ns"][0] < previous:
            raise ValueError("Verifier ran across steps")
        totals, previous = step_metrics(row)
        totals.update(_overlaps(row))
        totals["rollout_rows"] = totals.pop("steps")
        for j, g in enumerate(row["groups"]):
            if (
                (g["arm"], g["step"], g["group"]) != (arm, step, j)
                or g["case"] != order[2 * step + j]
                or len(g["sources"]) != 4
                or g["source_hashes"] != list(map(_sha, g["sources"]))
            ):
                raise ValueError(f"Unmatched training group at {arm}-{seed}/{step}/{j}")
            if arm in study.ARMS:
                totals.update(_signal(g, cases[g["case"]], seed, disagreements))
        metrics.append(totals)
    return metrics


def _sum(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return dict(total)


def build(root=ROOT):
    if training.panel_sha() != replay.PANEL:
        raise ValueError("Training panel changed")
    cases = {training.case(i)["name"]: i for i in range(training.COUNT)}
    inputs, rows, disagreements = {}, {}, []
    for seed in study.SEEDS:
        full = _read(prior.ROOT / f"train-full-{seed}.json")
        order = prior._train(full, "full", seed)
        if full["manifest"]["selection"]["panel_sha256"] != replay.PANEL:
            raise ValueError("Historical training panel changed")
        rows["full", seed] = _rows(full["trace"], "full", seed, order, cases, disagreements)
        for arm in study.ARMS:
            if arm == "uniform" and seed not in PAIRED_SEEDS:
                continue
            trace, inputs[f"{arm}-{seed}"] = _read_prefix(root, arm, seed, full["manifest"])
            rows[arm, seed] = _rows(trace, arm, seed, order, cases, disagreements)
    lengths = {s: min(len(rows[a, s]) for a in study.ARMS) for s in PAIRED_SEEDS}
    observed = {f"{a}-{s}": _sum(r) for (a, s), r in rows.items() if a in study.ARMS}
    by_arm = {a: _sum(v for k, v in observed.items() if k.startswith(f"{a}-")) for a in study.ARMS}
    matched = {str(s): {a: _sum(rows[a, s][:n]) for a in (*study.ARMS, "full")} for s, n in lengths.items()}
    totals = {a: _sum(v[a] for v in matched.values()) for a in (*study.ARMS, "full")}
    for entry in disagreements:
        entry["matched"] = entry["step"] < lengths.get(entry["seed"], 0)
    return {
        "status": "Unbalanced interrupted training traces. No evaluation scores or extrapolation.",
        "panel": replay.PANEL,
        "inputs": inputs,
        "missing_trace": "uniform-841",
        "all_observed": {"by_run": observed, "by_arm": by_arm, "combined": _sum(observed.values())},
        "matched": {"prefix_rows": {str(k): v for k, v in lengths.items()}, "by_seed": matched, "by_arm": totals},
        "known_disagreements": disagreements,
        "notes": [
            "Rows are written after rollout and verification but before the optimizer update. A trace does not "
            "establish the number of completed updates or the existence of a usable checkpoint.",
            "Only equal-length prefixes within each paired seed use historical full as a reference. Timings are "
            "summed host intervals within those rows, excluding updates, saves, startup, teardown and billing.",
            "CPU and GPU request overlaps intersect each first-wave check with the union of live second-wave requests. "
            "verifier_request_overlap_s counts simultaneous CPU and GPU overlap once. These are host measurements.",
            "Audited groups use their own online GPU labels. Independent failure-v1 replay labels are matched by "
            "panel, case and source SHA-256. They cross-check audited draws and are the only evidence for skipped "
            "draws. Nulls denote unavailable labels. Draw counts retain repeated siblings.",
            "Skipped groups have nonrandom cache coverage. Counts of known errors and changed preferences are "
            "lower bounds. A mismatch proves a changed mixed proxy ranking. A constant proxy needs both GPU "
            "outcomes present to prove a change. Otherwise incomplete groups remain unresolved.",
        ],
    }


def main():
    result = build()
    out = ROOT / "diagnostics.json"
    out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    sys.stdout.write(f"{out}\n")


if __name__ == "__main__":
    main()
