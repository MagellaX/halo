"""Fixed groups with both reward vectors observed. No training or code execution.

Errors are measured in normalized advantage space over nonidentical groups.
Uniform ties in the separate winner diagnostic refer to raw reward selection.
"""

from __future__ import annotations

import hashlib
import math
from itertools import combinations
from statistics import fmean

import numpy as np

from competition.audited_group_math import audit_corrected_advantage, group_advantage

PROBABILITIES = (0.25, 0.5)
STD_FLOOR = 0.01


def _rankings(cpu, gpu):
    counts = {"agree": 0, "reversed": 0, "cpu_tie": 0, "gpu_tie": 0, "both_tie": 0}
    for i, j in combinations(range(4), 2):
        x, y = cpu[i] - cpu[j], gpu[i] - gpu[j]
        if x == 0:
            counts["both_tie" if y == 0 else "cpu_tie"] += 1
        elif y == 0:
            counts["gpu_tie"] += 1
        else:
            counts["agree" if (x > 0) == (y > 0) else "reversed"] += 1
    return counts


def _measure(group, seed):
    name, family = group["name"], group["family"]
    if any(not isinstance(value, str) or not value.strip() for value in (name, family)):
        raise ValueError("Each group needs a name and family")
    cpu, gpu = (np.asarray(group[k], dtype=float) for k in ("cpu_rewards", "gpu_rewards"))
    if any(v.shape != (4,) or not np.all((v >= 0) & (v <= 1)) for v in (cpu, gpu)):
        raise ValueError("Expected four finite rewards in [0, 1] per verifier")
    sources = group.get("sources")
    identical = None
    if sources is not None:
        if len(sources) != 4 or isinstance(sources, str) or any(not isinstance(s, str) or not s for s in sources):
            raise ValueError("Expected four source identifiers")
        identical = len(set(sources)) == 1
        if not identical and len(set(zip(sources, cpu, gpu, strict=True))) != len(set(sources)):
            raise ValueError("Reuse each distinct program's scores within its group")
    cpu_s, gpu_s = float(group["cpu_s"]), float(group["gpu_s"])
    if not math.isfinite(cpu_s + gpu_s) or min(cpu_s, gpu_s) < 0 or (not identical and not gpu_s):
        raise ValueError("Invalid group timings")
    row = {"name": name, "family": family, "identical": identical, "metadata": group.get("metadata", {}),
           "cpu_s": cpu_s, "gpu_s": gpu_s}
    if identical:
        return row
    # Stable per-group coins retain the same decisions when grouping or reordering a replay.
    key = hashlib.sha256(f"gap-v1:{seed}:{name}".encode()).digest()
    coin = int.from_bytes(key[:8], "big") / 2**64
    q, a = group_advantage(cpu, STD_FLOOR), group_advantage(gpu, STD_FLOOR)
    cpu_flat, gpu_flat = np.ptp(cpu) == 0, np.ptp(gpu) == 0
    winner = float(gpu[cpu == cpu.max()].mean())
    return {
        **row, "coin": coin, "pairs": _rankings(cpu, gpu),
        "false_pass": int(((cpu > 0) & (gpu == 0)).sum()), "false_fail": int(((cpu == 0) & (gpu > 0)).sum()),
        "gpu_flat": bool(gpu_flat), "both_flat": bool(cpu_flat and gpu_flat),
        "missed": bool(cpu_flat and not gpu_flat), "spurious": bool(gpu_flat and not cpu_flat),
        "proxy_mse": float(np.mean((a - q) ** 2)), "gpu_energy": float(np.mean(a**2)),
        "proxy_winner_reward": winner, "full_winner_reward": float(gpu.max()),
        "realized_mse": {
            str(p): float(np.mean((audit_corrected_advantage(q, a, coin < p, p) - a) ** 2))
            for p in PROBABILITIES
        },
    }


def _audit(rows, p, cpu_s, gpu_s, proxy_mse):
    # The two policies share a coin. The random-only baseline can spend the CPU time on extra GPU groups.
    r = min(1.0, p + cpu_s / gpu_s)
    selected = [g for g in rows if g["coin"] < p]
    random_selected = [g for g in rows if g["coin"] < r]
    expected = (1 / p - 1) * proxy_mse
    random_expected = (1 / r - 1) * fmean(g["gpu_energy"] for g in rows)
    return {
        "audited_groups": len(selected), "random_groups": len(random_selected),
        "expected_s": cpu_s + p * gpu_s, "realized_s": cpu_s + sum(g["gpu_s"] for g in selected),
        "expected_mse": expected, "realized_mse": fmean(g["realized_mse"][str(p)] for g in rows),
        "random_probability": r, "random_expected_s": r * gpu_s,
        "random_realized_s": sum(g["gpu_s"] for g in random_selected), "random_expected_mse": random_expected,
        "random_realized_mse": fmean(g["gpu_energy"] * (int(g["coin"] < r) / r - 1) ** 2 for g in rows),
        "beats_random": expected < random_expected, "beats_proxy": expected < proxy_mse,
        "expected_reranked_winner_reward": fmean(
            p * g["full_winner_reward"] + (1 - p) * g["proxy_winner_reward"] for g in rows
        ),
    }


def _summary(groups):
    rows = [g for g in groups if not g["identical"]]
    header = {
        "groups": len(groups), "eligible_groups": len(rows), "identical_groups": len(groups) - len(rows),
        "unknown_source_groups": sum(g["identical"] is None for g in groups),
    }
    if not rows:
        return {**header, "audit": {}, "proxy_mse": None}
    cpu_s, gpu_s = (sum(g[k] for g in rows) for k in ("cpu_s", "gpu_s"))
    mse = fmean(g["proxy_mse"] for g in rows)
    return {
        **header, "cpu_s": cpu_s, "gpu_s": gpu_s, "proxy_mse": mse,
        "pairs": {k: sum(g["pairs"][k] for g in rows) for k in rows[0]["pairs"]},
        **{k: sum(g[k] for g in rows) for k in ("false_pass", "false_fail")},
        **{k + "_groups": sum(g[k] for g in rows) for k in ("gpu_flat", "both_flat", "missed", "spurious")},
        **{k: fmean(g[k] for g in rows) for k in ("proxy_winner_reward", "full_winner_reward")},
        "audit": {str(p): _audit(rows, p, cpu_s, gpu_s, mse) for p in PROBABILITIES},
    }


def analyze(groups, seed=731):
    """Summarize complete four-sibling groups using replay coins keyed by seed and unique group name.

    Input fields are name, family, cpu_rewards, gpu_rewards, cpu_s and gpu_s.
    Optional sources identify identical programs. When absent, assume the group is eligible.
    Only successful verifier sessions belong here. Metadata passes through unmodified.
    """
    rows = sorted((_measure(g, seed) for g in groups), key=lambda g: g["name"])
    if not rows or len({g["name"] for g in rows}) != len(rows):
        raise ValueError("Expected nonempty groups with unique names")
    families = sorted({g["family"] for g in rows})
    return {
        "seed": seed, "overall": _summary(rows), "groups": rows,
        "by_family": {f: _summary([g for g in rows if g["family"] == f]) for f in families},
        "scope": "One replay coin per group. Expected errors condition on the observed groups. "
                 "Cost matches in expectation using additive verifier seconds, capped at full coverage. "
                 "Winner rewards assume uniform ties and direct GPU reranking on selected groups. "
                 "Neither diagnostic estimates final policy quality.",
    }
