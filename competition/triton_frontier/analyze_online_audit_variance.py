"""Estimate conditional audit variance from live, partially audited RL traces.

Only audited groups reveal the full advantage. Inverse-probability weighting
estimates the average across the target policy's realized on-policy groups.
This is an advantage-space diagnostic, not a policy-gradient or quality result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from competition.audited_group_math import group_advantage

STD_FLOOR = 0.01
GROUP_SIZE = 4


def group_error(group: dict) -> float:
    proxy = group["proxy"]
    q = np.asarray([0.25 if item["passed"] else 0.0 for item in proxy["results"]]
                   if proxy["session_ok"] else [0.0] * GROUP_SIZE)
    full = np.asarray([item["reward"] for item in group["full"]])
    difference = group_advantage(full, STD_FLOOR) - group_advantage(q, STD_FLOOR)
    return float(np.mean(np.square(difference)))


def analyze(root: Path, arm: str, seeds: list[int], uniform_probability: float) -> dict:
    by_seed = {}
    all_groups = []
    for seed in seeds:
        path = (root / f"frontier-rl-modal-compiled2-{arm}-s{seed}-60"
                / "trace.jsonl")
        groups = [group for line in path.read_text(encoding="utf-8").splitlines()
                  for group in json.loads(line)["groups"] if not group["degenerate"]]
        all_groups.extend(groups)
        by_seed[str(seed)] = summarize(groups, uniform_probability)
    return {"arm": arm, "seeds": by_seed,
            "pooled": summarize(all_groups, uniform_probability),
            "interpretation": "Horvitz-Thompson estimate on each arm's realized on-policy groups; "
                              "counterfactual uniform auditing holds the groups fixed and does "
                              "not predict a uniform-trained policy's future trajectory"}


def summarize(groups: list[dict], uniform_probability: float) -> dict:
    audited = [group for group in groups if group["audited"]]
    n_groups = len(groups)
    actual = sum((1 - group["audit_probability"]) /
                 group["audit_probability"] ** 2 * group_error(group)
                 for group in audited) / n_groups
    uniform = sum((1 - uniform_probability) / uniform_probability /
                  group["audit_probability"] * group_error(group)
                  for group in audited) / n_groups
    return {"groups": n_groups, "audits": len(audited),
            "uniform_expected_audits": uniform_probability * n_groups,
            "actual_variance_estimate": actual,
            "uniform_variance_estimate_on_same_groups": uniform,
            "actual_over_uniform": actual / uniform if uniform else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("competition/triton_frontier/results"))
    parser.add_argument("--arm", choices=("audit", "targeted"), default="targeted")
    parser.add_argument("--seeds", nargs="+", type=int, default=[731, 732, 733])
    parser.add_argument("--uniform-probability", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.uniform_probability <= 1:
        parser.error("uniform probability must be in (0, 1]")
    sys.stdout.write(json.dumps(analyze(args.results, args.arm, args.seeds,
                                        args.uniform_probability), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
