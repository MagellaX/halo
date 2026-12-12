"""Fit a fixed linear selector on sampled training kernels. Score decisions with GPU retests."""

from __future__ import annotations

import ast
import hashlib
import math
from collections import Counter

import numpy as np

from competition.audited_group_math import group_advantage

from . import gap_panel as panel
from .gap_metrics import STD_FLOOR
from .gap_policy import FAST_REWARD, MASKS, RIDGE, P

KINDS = ("draw0", "draw1")
OPS = ("sum", "where", "rsqrt", "load", "store", "exp")


def _features(source, cols):
    """Parse only. No reference implementation, generated program or input tensor is executed."""
    counts, masked, failed = Counter(), 0, False
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        failed = True
    else:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl"):
                continue
            op = node.func.attr
            counts[op] += 1
            if op == "load" and (len(node.args) > 1 or any(kw.arg == "mask" for kw in node.keywords)):
                masked += 1
    padding = 1 - cols / (1 << (cols - 1).bit_length())
    return [float(failed), math.log1p(sum(bool(s.strip()) for s in source.splitlines())),
            *(math.log1p(counts[k]) for k in OPS), masked / max(1, counts["load"]),
            min(1, counts["where"] / max(1, counts["sum"])), padding * bool(counts["sum"])]


def _split(groups):
    rows = sorted(groups, key=lambda g: (g["metadata"]["id"], g["kind"]))
    if len(rows) != 2 * panel.COUNT or len({g["name"] for g in rows}) != len(rows):
        raise ValueError("Expected two sampled groups per task")
    train, test = [], []
    for j, g in enumerate(rows):
        meta, case = g["metadata"], panel.case(j // 2)
        if (g["kind"] != KINDS[j % 2] or g["family"] != case["family"]
                or any(meta[k] != case[k] for k in ("id", "rows", "cols", "split"))):
            raise ValueError("Wrong group, shape or formula")
        src = g["programs"]
        if not isinstance(src, list) or len(src) != 4 or not all(isinstance(s, str) for s in src):
            raise ValueError("Missing program text")
        if "sources" in g and [panel._sha(s) for s in src] != g["sources"]:
            raise ValueError("Source digest mismatch")
        if min(g["cpu_s"], g["gpu_s"]) <= 0 or not math.isfinite(g["cpu_s"] + g["gpu_s"]):
            raise ValueError("Expected inclusive verification timings")
        (train if case["split"] == "train" else test).append(g)
    return train, test


def _labels(values):
    y = np.asarray(values, dtype=float)
    if y.shape != (len(values), 4) or not np.all((y >= 0) & (y <= 1)):
        raise ValueError("Expected four finite reward labels")
    return y


def _design(groups):
    static = np.array([[_features(s, g["metadata"]["cols"]) for s in g["programs"]] for g in groups])
    cpu = _labels([g["cpu_rewards"] for g in groups])
    x = np.concatenate([static, (cpu > 0)[..., None]], axis=-1)
    return x - x.mean(axis=1, keepdims=True), cpu


def _ridge(train, test, targets):
    x = train.reshape(-1, train.shape[-1])
    y = targets.reshape(-1, x.shape[0])
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y.T)
    scores = weights.T @ test.reshape(-1, x.shape[1]).T
    return scores.reshape(-1, len(test), 4)


def _fit(train, test_x, test_cpu, test_cpu_s):
    x, cpu = _design(train)
    proxy = np.stack([group_advantage(row, STD_FLOOR) for row in cpu])
    gpu = _labels([g["gpu_rewards"] for g in train])
    full = np.stack([group_advantage(row, STD_FLOOR) for row in gpu])
    cpu_s = sum(g["cpu_s"] for g in train)
    gpu_s = np.array([g["gpu_s"] for g in train], dtype=float)
    q = min(1.0, P + (cpu_s + test_cpu_s) / gpu_s.sum())
    # One uniform variate per task selects both groups. GPU-only uses the same variate.
    ids = [g["metadata"]["id"] for g in train[::2]]
    coins = np.array([[int.from_bytes(hashlib.sha256(f"gap-rank-v1:{s}:{i}".encode()).digest()[:8], "big")
                       / 2**64 for i in ids] for s in range(MASKS)]).repeat(2, axis=1)
    audit, random = coins < P, coins < q
    corrected = proxy + audit[..., None] * (full - proxy) / P
    static, test_static = x[..., :-1], test_x[..., :-1]
    scores = {
        "uniform": np.zeros_like(test_cpu), "cpu": test_cpu, "proxy": _ridge(x, test_x, proxy),
        "full": _ridge(x, test_x, full), "audit": _ridge(x, test_x, corrected),
        # Use the same CPU feature and audit coins, but remove the control variate.
        "matched_ips": _ridge(x, test_x, audit[..., None] * full / P),
        "full_static": _ridge(static, test_static, full),
        "random": _ridge(static, test_static, random[..., None] * full / q),
    }
    seconds = {"uniform": 0, "cpu": test_cpu_s, "proxy": cpu_s + test_cpu_s,
               "full": cpu_s + test_cpu_s + gpu_s.sum(), "audit": cpu_s + test_cpu_s + P * gpu_s.sum(),
               "full_static": gpu_s.sum(), "random": q * gpu_s.sum()}
    seconds["matched_ips"] = seconds["audit"]
    training = {"n": len(train), "p": P, "q": float(q), "cpu_s": float(cpu_s), "test_cpu_s": float(test_cpu_s),
                "gpu_s": float(gpu_s.sum()), "expected_s": {k: float(v) for k, v in seconds.items()}}
    costs = {"audit_groups": audit.sum(axis=1), "random_groups": random.sum(axis=1),
             "audit_s": cpu_s + test_cpu_s + audit @ gpu_s, "random_s": random @ gpu_s}
    return scores, training, costs


def _summary(rewards, fast, selector):
    arms, paired = {}, {}
    for k, v in rewards.items():
        values = v[:, selector]
        arms[k] = {"mean_reward": float(values.mean()), "fast_rate": float(fast[k][:, selector].mean()),
                   "retest_means": values.mean(axis=(0, 1)).tolist()}
        if k != "audit":
            delta = (rewards["audit"][:, selector] - values).mean(axis=-1)
            paired[f"audit_vs_{k}"] = {
                "mean_delta": float(delta.mean()), "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum()),
                "masks_ahead": int((delta.mean(axis=1) > 0).sum()),
            }
    return {"test_groups": int(selector.sum()), "masks": MASKS, "arms": arms, "paired": paired}


def analyze(groups):
    """Use all sampled test groups. Only CPU labels, static features and costs reach the fitted selectors."""
    train, test = _split(groups)
    test_x, test_cpu = _design(test)
    scores, training, costs = _fit(train, test_x, test_cpu, sum(g["cpu_s"] for g in test))
    later = np.stack([_labels([g["repeats"][key] for g in test]) for key in ("retest1", "retest2")], axis=-1)
    rewards, fast = {}, {}
    for k, v in scores.items():
        tied = np.broadcast_to(v == v.max(axis=-1, keepdims=True), (MASKS, len(test), 4))
        # Integrate over exact top ties, then average readouts. Never substitute a GPU winner.
        weights = tied / tied.sum(axis=-1, keepdims=True)
        rewards[k] = np.einsum("sga,gar->sgr", weights, later)
        fast[k] = np.einsum("sga,gar->sgr", weights, later > FAST_REWARD)
    means = {k: v.mean(axis=(1, 2)) for k, v in rewards.items()}
    family = np.array([g["family"] for g in test])
    return {
        "training": training,
        "overall": _summary(rewards, fast, np.ones(len(test), dtype=bool)),
        "by_family": {f: _summary(rewards, fast, family == f) for f in sorted(panel.HELD)},
        "seeds": [{"seed": s, **{k: v[s].item() for k, v in costs.items()},
                   "mean_reward": {k: float(v[s]) for k, v in means.items()}} for s in range(MASKS)],
        "scope": "Linear selection among four generated kernels. Primary score averages two held-out GPU retests. "
                 "Uniform exact ties. The 256 audit masks reuse tasks and timings. Counts pool masks and groups. "
                 "Time sums cover verification for training plus one deployment on the test panel. "
                 "GPU-only coverage is capped at 100%. No language-model weight change.",
    }
