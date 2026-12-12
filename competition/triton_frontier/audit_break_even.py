"""Compare conditional advantage error at equal expected verifier time on logged groups.

Never rerun submissions. Use only uniform randomized audit arms with complete
CPU and GPU measurements for the sampled groups. Keep all reported seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np

from competition.audited_group_math import audit_corrected_advantage, group_advantage

from .analyze_reward_signal import ROOT, SEEDS, score


def _sha(text):
    return hashlib.sha256(text.encode())


def _mse(v):
    return float(np.mean(v**2))


def _same(logged, computed):
    if not np.allclose(logged, computed, atol=1e-10, rtol=0):
        raise ValueError("Logged advantage differs from reconstructed advantage")


def _flip_costs(hashes, q, full):
    """Worst squared error per number of faulty source labels in one group."""
    ids = list(dict.fromkeys(hashes))
    costs = [0.0] * (len(ids) + 1)
    for mask in product((False, True), repeat=len(ids)):
        flips = [mask[ids.index(key)] for key in hashes]
        changed = np.where(flips, 0.25 - q, q)
        costs[sum(mask)] = max(costs[sum(mask)], _mse(group_advantage(changed, 0.01) - full))
    return costs


def stress(groups: list[dict], random_only_mse: float, p: float) -> dict:
    """Exact worst case for at most k flips, sharing one label per source within group."""
    # dp[k] stores the largest sum of group errors attainable with exactly k flips.
    dp = [0.0]
    for group in groups:
        costs = group["flip_costs"]
        updated = [0.0] * (len(dp) + len(costs) - 1)
        for k, accumulated in enumerate(dp):
            for extra, cost in enumerate(costs):
                updated[k + extra] = max(updated[k + extra], accumulated + cost)
        dp = updated
    worst = np.maximum.accumulate(dp) * (1 / p - 1) / len(groups)
    boundary = next((i for i, value in enumerate(worst) if value >= random_only_mse), None)
    return {
        "fewest_flips_to_lose_edge": boundary,
        "worst_corrected_mse_at_most_k_flips": {
            k: float(value) for k, value in enumerate(worst) if k <= (boundary if boundary is not None else 5)
        },
    }


def observations(trace: Path, seed: int) -> tuple[int, list[dict]]:
    records = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    if not records or [r["step"] for r in records] != list(range(len(records))):
        raise ValueError("Incomplete or reordered trace")
    eligible, observed = 0, []
    for record in records:
        for group in record["groups"]:
            if group["arm"] != "audit" or group["reward_objective"] != "compiled2":
                raise ValueError("Expected a compiled2 uniform audit trace")
            hashes = group["source_hashes"]
            if len(hashes) != 4 or [_sha(s).hexdigest() for s in group["sources"]] != hashes:
                raise ValueError("Source identity or group size changed")
            if group["degenerate"] != (len(set(hashes)) == 1):
                raise ValueError("Invalid degenerate group flag")
            if group["degenerate"]:
                _same(group["corrected_advantage"], np.zeros(4))
                continue
            eligible += 1
            p = group["audit_probability"]
            cpu = group["proxy"]
            if not cpu["session_ok"] or not 0 < p < 1 or len(cpu["results"]) != 4:
                raise ValueError("This analysis requires successful proxy sessions and random audits")
            key = f"triton-frontier-audit-v1:{seed}:{group['step']}:{group['group']}:{group['case']}"
            audited = int.from_bytes(_sha(key).digest()[:8], "big") / 2**64 < p
            if audited != group["audited"] or group["step"] != record["step"]:
                raise ValueError("Recomputed selection disagrees with trace")
            q = np.array([0.25 if r["passed"] else 0.0 for r in cpu["results"]])
            proxy = group_advantage(q, 0.01)
            if not audited:
                if group["full"] or group["full_calls"]:
                    raise ValueError("Full verifier data on a skipped group")
                _same(group["corrected_advantage"], proxy)
                continue
            gpu = group["full"]
            by_source = dict(zip(hashes, gpu, strict=True))
            if len(by_source) != group["full_calls"] or any(f != by_source[h] for h, f in zip(hashes, gpu, strict=True)):
                raise ValueError("Inconsistent duplicated source or call count")
            rewards = np.array([score(f["verdict"]) for f in gpu])
            _same([f["reward"] for f in gpu], rewards)
            full = group_advantage(rewards, 0.01)
            corrected = audit_corrected_advantage(proxy, full, True, p)
            _same(group["corrected_advantage"], corrected)
            _same(p * corrected + (1 - p) * proxy, full)
            # Both outcomes of a Bernoulli audit are known on a fully observed group.
            conditional_mse = p * _mse(corrected - full) + (1 - p) * _mse(proxy - full)
            if not math.isclose(conditional_mse, (1 / p - 1) * _mse(proxy - full), abs_tol=1e-12):
                raise ValueError("Audit identity failed")
            observed.append({
                "seed": seed, "step": record["step"], "case": group["case"], "p": p,
                "proxy_s": cpu["wall_s"], "full_s": sum(f["verifier_s"] for f in by_source.values()),
                "calls": len(by_source), "disagreements": int(np.count_nonzero((q > 0) != (rewards > 0))),
                "shared_errors": sum(bool(r.get("error") and (v["verdict"]["error"] or v["verdict"]["test_errors"]))
                                     for r, v in zip(cpu["results"], gpu, strict=True)),
                "full_energy": _mse(full), "residual_energy": _mse(proxy - full),
                "flip_costs": _flip_costs(hashes, q, full),
                "all_correct": bool(np.all(rewards > 0)),
            })
    return eligible, observed


def compare(groups: list[dict]) -> dict:
    """Fixed-group expectation over a new audit draw. Timing is additive."""
    if not groups or len({g["p"] for g in groups}) != 1:
        raise ValueError("A uniform sample of fully observed groups is required")
    p = groups[0]["p"]
    cpu, gpu = (sum(g[k] for g in groups) for k in ("proxy_s", "full_s"))
    if not 0 < p < 1 or gpu <= 0 or cpu < 0 or not math.isfinite(cpu + gpu):
        raise ValueError("Invalid probability or timing")
    random_p = min(1.0, p + cpu / gpu)
    residual = sum(g["residual_energy"] for g in groups) / len(groups)
    signal = sum(g["full_energy"] for g in groups) / len(groups)
    corrected = (1 / p - 1) * residual
    random_only = (1 / random_p - 1) * signal
    return {
        "groups": len(groups), "full_calls": sum(g["calls"] for g in groups),
        "proxy_disagreements_with_repeats": sum(g["disagreements"] for g in groups),
        "both_reported_errors_with_repeats": sum(g["shared_errors"] for g in groups),
        "proxy_seconds": cpu, "full_seconds": gpu, "proxy_over_full": cpu / gpu,
        "audit_probability": p, "random_only_probability": random_p,
        "audit_expected_seconds": cpu + p * gpu, "random_only_expected_seconds": random_p * gpu,
        "residual_over_signal": residual / signal if signal else None,
        "break_even_residual_ratio": (1 / random_p - 1) / (1 / p - 1),
        "corrected_mse": corrected, "random_only_mse": random_only,
        "proxy_only_mse": residual, "corrected_over_random": corrected / random_only if random_only else None,
        "label_sensitivity": stress(groups, random_only, p),
        "all_correct_groups": sum(g["all_correct"] for g in groups),
        "max_single_group_residual_share": (
            max(g["residual_energy"] for g in groups) / (residual * len(groups)) if residual else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate training seeds")
    pooled, runs = [], {}
    for seed in args.seeds:
        path = args.results / f"frontier-rl-modal-compiled2-audit-s{seed}-60" / "trace.jsonl"
        eligible, obs = observations(path, seed)
        runs[seed] = {"eligible": eligible, **compare(obs)}
        pooled.extend(obs)
    report = {
        "per_seed": runs, "pooled": compare(pooled),
        "scope": "Fixed observed groups only. Expected verifier work and advantage MSE under a fresh "
                 "coin. No counterfactual policy or dollar outcome.",
    }
    sys.stdout.write(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
