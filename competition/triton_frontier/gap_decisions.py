"""Separate validation measurements from the label that selects each kernel."""

from __future__ import annotations

import copy
from collections import Counter
from statistics import fmean

from . import gap_metrics, gap_policy


def _value(scores, readout):
    best = max(scores)
    return fmean(y for x, y in zip(scores, readout, strict=True) if x == best)


def _mean_later(g):
    return list(map(fmean, zip(g["repeats"]["retest1"], g["repeats"]["retest2"], strict=True)))


def _priorities(rows):
    count = [len({s for s, q in zip(g["sources"], g["cpu_rewards"], strict=True) if q > 0}) for g in rows]
    remaining = len(rows) // 4
    probabilities = [0.0] * len(rows)
    for n in (4, 3, 2):
        idx = [i for i, k in enumerate(count) if k == n]
        p = min(1.0, remaining / len(idx)) if idx else 0
        for i in idx:
            probabilities[i] = p
        remaining -= min(remaining, len(idx))
    return probabilities


def direct(groups):
    """Use original GPU scores only to choose and fresh measurements only to grade."""
    rows = [g for g in groups if len(set(g["sources"])) > 1]
    if not rows:
        return {"eligible": 0}
    p = _priorities(rows)
    cpu = sum(r["cpu_s"] for r in rows)
    gpu = sum(r["gpu_s"] for r in rows)
    cost = cpu + sum(rate * r["gpu_s"] for r, rate in zip(rows, p, strict=True))
    q = min(1.0, cost / gpu)
    uniform = fmean(p)
    weights = {"cpu_only": [0.0] * len(rows), "targeted": p, "uniform": [uniform] * len(rows),
               "full": [1.0] * len(rows), "gpu_only_matched": [q] * len(rows)}
    weights.update({"uniform_25": [0.25] * len(rows), "uniform_50": [0.5] * len(rows)})
    results = {}
    for arm, rates in weights.items():
        charges = 0 if arm in ("full", "gpu_only_matched") else cpu
        primary, independent, solved, correct, each = [], [], [], [], [[], []]
        for g, rate in zip(rows, rates, strict=True):
            scores = g["gpu_rewards"]
            baseline = g["cpu_rewards"] if arm != "gpu_only_matched" else [0.0] * 4
            charges += rate * g["gpu_s"]
            primary.append(rate * max(scores) + (1 - rate) * _value(baseline, scores))
            for i, run in enumerate(("retest1", "retest2")):
                measurement = g["repeats"][run]
                value = rate * _value(scores, measurement) + (1 - rate) * _value(baseline, measurement)
                independent.append(value)
                each[i].append(value)
                passed = [float(v > 0) for v in measurement]
                correct.append(rate * _value(scores, passed) + (1 - rate) * _value(baseline, passed))
                fast = [float(v > gap_policy.FAST_REWARD) for v in measurement]
                solved.append(rate * _value(scores, fast) + (1 - rate) * _value(baseline, fast))
        results[arm] = {"groups_audited": sum(rates), "seconds": charges,
                        "selection_reward": fmean(primary), "independent_reward": fmean(independent),
                        "independent_fast_rate": fmean(solved), "reward_by_repeat": list(map(fmean, each)),
                        "independent_correct_rate": fmean(correct)}
    return {"eligible": len(rows), "n": len(groups), "arms": results,
            "independent_correctness_flips": sum(
                (a > 0) != (b > 0) for g in rows for rep in ("retest1", "retest2")
                for a, b in zip(g["gpu_rewards"], g["repeats"][rep], strict=True))}


def _counts(groups):
    cells, reasons, unique = Counter(), Counter(), set()
    for g in groups:
        for j, (s, c, y, d) in enumerate(zip(g["sources"], g["cpu_rewards"], g["gpu_rewards"],
                                             g["diagnosis"], strict=True)):
            label = ("tp" if y else "fp") if c else ("fn" if y else "tn")
            cells[label] += 1
            if d:
                unique.add((g["metadata"]["id"], s))
                reasons[d] += 1
                if g["kind"] == "precision":
                    reasons[["teacher", "fp16", "bf16", "clip"][j]] += 1
    return {"draws": sum(cells.values()), "confusion": dict(cells), "errors": dict(reasons),
            "distinct_case_source_errors": len(unique)}


def gate(natural):
    train = [g for g in natural if g["metadata"]["split"] == "train"]
    good, repeated = {}, {}
    for g in train:
        q, y = g["cpu_rewards"], g["gpu_rewards"]
        delta = max(y) - _value(q, y)
        if delta >= 0.05:
            good[g["name"]] = delta
            if "train_ties" in g["repeats"]:
                later = g["repeats"]["train_ties"]
                gain = _value(y, later) - _value(q, later)
                if gain >= 0.05:
                    repeated[g["name"]] = gain
    families = sorted({g["family"] for g in train if g["name"] in good})
    confirmed = sorted({g["family"] for g in train if g["name"] in repeated})
    return {"groups": len(train), "qualifying": good, "families": families,
            "met": len(good) >= 10 and len(families) >= 3, "confirmed": repeated,
            "confirmed_families": confirmed, "repeat_met": len(repeated) >= 10 and len(confirmed) >= 3}


def analyze(groups):
    natural = [g for g in groups if g["kind"].startswith("draw")]
    launch = [g for g in groups if g["kind"] == "launch"]
    precision = [g for g in groups if g["kind"] == "precision"]
    result = {"gate": gate(natural)}
    if any(min(g["gpu_rewards"]) <= 0 for g in launch) or any(g["gpu_rewards"][0] <= 0 for g in precision):
        raise ValueError("A control implementation failed. Report the invalid panel.")
    for name, bank in (("generated", natural), ("launch", launch), ("precision", precision)):
        test = [r for r in bank if r["metadata"]["split"] == "test"]
        report = gap_metrics.analyze(bank)
        result[name] = {"all": _counts(bank), "test": _counts(test),
                        "by_family": {k: _counts([g for g in bank if g["family"] == k]) for k in report["by_family"]},
                        "advantage": report["overall"], "held_out_decisions": direct(test),
                        "held_out_by_family": {k: direct([g for g in test if g["family"] == k])
                                               for k in sorted({g["family"] for g in test})}}
    policy = gap_policy.analyze(launch)
    independent = {}
    for run in ("retest1", "retest2"):
        checked = copy.deepcopy(launch)
        for g in checked:
            if g["metadata"]["split"] == "test":
                g["gpu_rewards"] = g["repeats"][run]
        rerun = gap_policy.analyze(checked)
        for first, second in zip(policy["seeds"], rerun["seeds"], strict=True):
            if any(w != second["warps"][k] for k, w in first["warps"].items() if k != "oracle"):
                raise ValueError("Test labels changed action selection")
        independent[run] = {k: rerun[k] for k in ("overall", "by_family")}
    result["launch_policy"] = policy
    result["launch_checks"] = independent
    return result
