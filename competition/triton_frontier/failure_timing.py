"""Validate the two-wave training contract and compute wall-time overlap without double counting."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter

from .coverage_report import ARMS, _read
from .failure_report import ROOT, SEEDS, _train


def union_ns(intervals):
    right, elapsed = 0, 0
    for lo, hi in sorted(intervals):
        if lo <= 0 or hi < lo:
            raise ValueError("Invalid monotonic interval")
        elapsed += max(0, hi - max(lo, right))
        right = max(right, hi)
    return elapsed


def overlap_ns(span, other):
    if not span:
        return 0
    left, right = span
    return union_ns([(max(left, a), min(right, b)) for a, b in other if a < right and left < b])


def step_metrics(row):
    groups = row["groups"]
    waves = [g["pipeline"] for g in groups]
    start, end = waves[0]["wave_ns"][0], waves[1]["wave_ns"][1]
    if len(groups) != 2 or waves[0]["wave_ns"][1] > waves[1]["wave_ns"][0]:
        raise ValueError("Generation order changed")
    checks = []
    totals = Counter(steps=1, groups=2, rollout_s=(end - start) * 1e-9)
    for g, w in zip(groups, waves, strict=True):
        left, right = w["wave_ns"]
        if (left >= right or w["weight_step"] != row["step"] or len(w["requests_ns"]) != 4
                or any(not left <= a < b <= right for a, b in w["requests_ns"])
                or len(w["tokens"]) != 4 or min(w["tokens"]) <= 0):
            raise ValueError("Invalid episode interval, generated tokens or stale weights")
        totals.update(tokens=sum(w["tokens"]), active_groups=int(any(g["corrected_advantage"])),
                      identical_groups=int(g["degenerate"]), eligible_groups=int(not g["degenerate"]),
                      expected_sessions=g["audit_probability"], full_sessions=g["full_sessions"],
                      full_calls=g["full_calls"])
        if g["full_sessions"] != int(g["audited"]) or g["full_calls"] != g["unique_sources"] * int(g["audited"]):
            raise ValueError("Invalid full-session count")
        for key, expected, measured in (("cpu", bool(g["proxy"]), (g["proxy"] or {}).get("wall_s", 0)),
                                        ("gpu", g["audited"], g["full_batch_wall_s"])):
            span = w.get(key + "_ns")
            if bool(span) != expected:
                raise ValueError("Missing or extra verifier timing")
            if span:
                a, b = span
                duration = (b - a) * 1e-9
                if a < right or not 0 < measured <= duration + 1e-5:
                    raise ValueError("Invalid check timing")
                checks.append(span)
                totals[key + "_s"] += duration
                totals[key + "_checks"] += 1
    for key in ("cpu", "gpu"):
        span = waves[0].get(key + "_ns")
        overlap = overlap_ns(span, waves[1]["requests_ns"])
        totals[key + "_request_overlap_s"] = overlap * 1e-9
        totals[key + "_overlap_steps"] = int(overlap > 0)
        totals[key + "_opportunities"] = int(bool(span))
    totals["verifier_union_s"] = union_ns(checks) * 1e-9
    finish = max([end, *(b for _, b in checks)])
    totals["post_generation_tail_s"] = (finish - end) * 1e-9
    totals["rollout_through_checks_s"] = (finish - start) * 1e-9
    return totals, finish


def measure(doc, arm, seed):
    order = _train(doc, arm, seed)
    cfg = doc["manifest"]["config"]
    locked = {"enable_prefetch": False, "sync_weights_every_n_steps": 1, "learning_rate": 5e-6,
              "rollout_temperature": 0.8, "rollout_top_p": 0.95, "rollout_max_tokens": 1024,
              "per_device_train_batch_size": 8, "gradient_accumulation_steps": 1, "lora_r": 16}
    if any(cfg[k] != v for k, v in locked.items()):
        raise ValueError("Unexpected configuration")
    norms = {h["step"]: h["grad_norm"] for h in doc["history"] if h.get("grad_norm") is not None}
    if set(norms) != set(range(1, 25)) or any(not math.isfinite(n) or n < 0 for n in norms.values()):
        raise ValueError("Missing gradient record")
    totals, previous = Counter(), 0
    for row in doc["trace"]:
        if row["groups"][0]["pipeline"]["wave_ns"][0] < previous:
            raise ValueError("Verifier ran across steps")
        stats, previous = step_metrics(row)
        totals.update(stats)
        totals["nonzero_grad_steps"] += int(norms[row["step"] + 1] > 0)
    totals.update(trainer_s=doc["result"]["wall_s"], server_through_summary_s=doc["result"]["modal_wall_s"])
    return totals, order


def build(seeds):
    runs = {}
    totals = {arm: Counter() for arm in ARMS}
    for seed in seeds:
        ordered = []
        for arm in ARMS:
            key = f"{arm}-{seed}"
            runs[key], order = measure(_read(ROOT / f"train-{key}.json"), arm, seed)
            ordered.append(order)
            totals[arm].update(runs[key])
        if ordered.count(ordered[0]) != 3:
            raise ValueError("Unpaired training prompts")
    return {"seeds": seeds, "runs": runs, "totals": totals}


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--seeds", default="841,842,843")
    seeds = [int(s) for s in arg.parse_args().seeds.split(",")]
    if not set(seeds) <= set(SEEDS) or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid seeds")
    out = ROOT / ("times-" + "-".join(map(str, seeds)) + ".json")
    out.write_text(json.dumps(build(seeds), indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    sys.stdout.write(str(out) + "\n")


if __name__ == "__main__":
    main()
