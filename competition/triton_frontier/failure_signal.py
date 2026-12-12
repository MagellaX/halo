"""Compare the reward-derived advantages on identical observed programs, conditional on the traces."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

from competition.audited_group_math import group_advantage

from .coverage_report import _passed, _read
from .failure_data import case
from .failure_report import ROOT, SEEDS
from .modal_failure_replay import _record, entries, summarize


def errors(q, y, used, p):
    """Per-completion squared error. The expectation holds the group fixed and redraws only its coin."""
    cheap = group_advantage(q, 0.01)
    exact = group_advantage(y, 0.01)
    baseline = float(np.mean(np.square(cheap - exact)))
    realized = float(np.mean(np.square(np.asarray(used) - exact)))
    return {"proxy_error": baseline, "used_error": realized,
            "coin_expected_error": baseline * (1 - p) / p if p else baseline}


def diagnose(seeds):
    stats, unique, misses = defaultdict(Counter), defaultdict(set), []
    cache = {}
    for seed in seeds:
        if summarize(seed) != _read(ROOT / f"replay-{seed}.json"):
            raise ValueError("Replay aggregate inconsistent")
        for i, g in entries(seed):
            if g["proxy"] is None:
                continue
            if (seed, i) not in cache:
                cache[seed, i] = _record(seed, i)["outcomes"]
            y = [_passed(cache[seed, i][h]) for h in g["source_hashes"]]
            q = [r["passed"] for r in g["proxy"]["results"]]
            p = g["audit_probability"]
            arm = g["arm"]
            family = case(i)["family"]
            e = errors(q, y, g["corrected_advantage"], p)
            changed = e["proxy_error"] > 0
            wrong = sum(a != b for a, b in zip(q, y, strict=True))
            labels = [arm, f"{arm}-{seed}", f"{arm}-{family}", f"{arm}-p{p}",
                      f"{arm}-" + ("softmax" if family.startswith("prob") else "center")]
            for label in labels:
                stats[label].update(
                    groups=1, draws=len(q), false_accepts=sum(a and not b for a, b in zip(q, y, strict=True)),
                    false_rejects=sum(b and not a for a, b in zip(q, y, strict=True)),
                    wrong=wrong, different_labels=int(wrong > 0), expected_audits=p, actual_audits=int(g["audited"]),
                    different_advantages=int(changed), caught=int(changed and g["audited"]),
                    missed=int(changed and not g["audited"]), mixed=int(len(set(y)) == 2), **e,
                )
                unique[label].update((i, h) for h in g["source_hashes"])
            if wrong:
                misses.append({"arm": arm, "seed": seed, "case": g["case"], "step": g["step"], "group": g["group"],
                               "audited": g["audited"], "probability": p, "proxy": q, "truth": y,
                               "changed_advantage": changed, "applied": g["corrected_advantage"]})
    for label, counts in stats.items():
        counts["distinct_pairs"] = len(unique[label])
        for k in ("proxy_error", "used_error", "coin_expected_error"):
            counts[k] /= counts["groups"]
    audit = stats["audit"]
    mean_p = audit["expected_audits"] / audit["groups"]
    return {
        "seeds": seeds, "stats": dict(stats), "disagreements": misses,
        "uniform_expected_error_same_expected_checks": audit["proxy_error"] * (1 - mean_p) / mean_p,
        "combined_distinct_pairs": len(unique["proxy"] | unique["audit"]),
        "metric": "Mean squared difference from full normalized advantages on nonidentical groups. "
                  "Conditional on observed groups. No model gradient or policy-level counterfactual.",
    }


if __name__ == "__main__":
    out = ROOT / "signal.json"
    out.write_text(json.dumps(diagnose(list(SEEDS)), indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    sys.stdout.write(str(out) + "\n")
