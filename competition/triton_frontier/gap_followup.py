"""Keep error discovery, winner selection and learning distinct on the same archive."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from . import gap_decisions as decisions
from .gap_repair import repair, softmax


def opportunity(groups):
    """Retain all test groups, attributing gains to the original global mask."""
    rows = [g for g in groups if g["metadata"]["split"] == "test"]
    eligible = [g for g in rows if len(set(g["sources"])) > 1]
    probs = dict(zip([g["name"] for g in eligible], decisions._priorities(eligible), strict=True))
    trace = []
    for g in rows:
        c, y = g["cpu_rewards"], g["gpu_rewards"]
        later = decisions._mean_later(g)
        base = decisions._value(c, later)
        full = decisions._value(y, later)
        p = probs.get(g["name"], 0.0)
        trace.append({"name": g["name"], "family": g["family"], "id": g["metadata"]["id"], "p": p,
                      "distinct": len(set(g["sources"])), "valid": sum(x > 0 for x in y),
                      "passes": sum(x > 0 for x in c), "cpu": base, "full": full, "gain": p * (full - base),
                      "targeted": base + p * (full - base)})
    counts = Counter()
    for r in trace:
        counts["all_identical"] += int(r["distinct"] == 1)
        counts["zero_valid"] += int(r["valid"] == 0)
        counts["no_cpu_pass"] += int(r["passes"] == 0)
        counts["gain_above_005"] += int(r["gain"] >= 0.05)
    def summarize(items):
        return {k: fmean(r[k] for r in items) for k in ("cpu", "targeted", "full", "gain")}
    return {"n": len(rows), "counts": counts, "all": summarize(trace), "trace": trace,
            "by_family": {f: summarize([r for r in trace if r["family"] == f])
                          for f in sorted({r["family"] for r in trace})}}


def discovery(groups):
    """Post hoc safety triage. Audit an entire group if a passing program matches a repair pattern."""
    rows = [g for g in groups if g["metadata"]["split"] == "test"]
    flagged = []
    counts = Counter()
    for g in rows:
        risky = [q > 0 and bool(repair(s) or softmax(s)) for s, q in zip(g["programs"], g["cpu_rewards"], strict=True)]
        if any(risky):
            flagged.append(g["name"])
        for risk, q, y in zip(risky, g["cpu_rewards"], g["gpu_rewards"], strict=True):
            counts["false_accepts"] += int(q > 0 and not y)
            counts["caught_in_flagged_groups"] += int(any(risky) and q > 0 and not y)
            counts["pattern_false_accepts"] += int(risk and not y)
            counts["pattern_true_accepts"] += int(risk and y > 0)
            counts["total_true_accepts"] += int(q > 0 and y > 0)
    n = len(rows)
    cpu = sum(g["cpu_s"] for g in rows)
    gpu = sum(g["gpu_s"] for g in rows)
    extra = sum(g["gpu_s"] for g in rows if g["name"] in flagged)
    return {"n": n, "flagged": flagged, "counts": counts, "cpu_s": cpu, "gpu_s": gpu, "extra_s": extra,
            "uniform_expected_caught_same_count": len(flagged) / n * counts["false_accepts"],
            "uniform_expected_caught_same_seconds": extra / gpu * counts["false_accepts"]}


def compare(groups):
    test = [g for g in groups if g["metadata"]["split"] == "test"]
    cells = Counter()
    for g in groups:
        for q, y in zip(g["cpu_rewards"], g["gpu_rewards"], strict=True):
            cells[("tp" if y else "fp") if q else ("fn" if y else "tn")] += 1
    return {"confusion": dict(cells), "held_out": decisions.direct(test),
            "opportunity": opportunity(groups), "discovery": discovery(groups)}
