"""Train four-action launch policies on fixed measurements, holding out entire formulas."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from competition.audited_group_math import group_advantage

from . import gap_panel as panel
from .gap_metrics import STD_FLOOR

MASKS = 256
P = 0.25
RIDGE = 1.0
FAST_REWARD = 0.25 + 0.75 * math.log2(1.05)
DEFAULT = panel.WARPS.index(4)
PREFERENCE = np.array([DEFAULT, 0, 1, 3])


def _features(meta):
    w, h = math.log2(meta["cols"] / 512), math.log2(meta["rows"] / 512)
    return [1, w, h, w * h, w * w, h * h]


def _choose(scores):
    """Return action indices. Exact ties prefer four warps, then one, two and eight."""
    return PREFERENCE[scores[..., PREFERENCE].argmax(axis=-1)]


def _split(groups):
    ordered = sorted(groups, key=lambda g: g["metadata"]["id"])
    if len(ordered) != panel.COUNT or len({g["name"] for g in ordered}) != panel.COUNT:
        raise ValueError("Expected one launch group per panel item")
    train, test = [], []
    for i, g in enumerate(ordered):
        case, meta = panel.case(i), g["metadata"]
        if g["family"] != case["family"] or any(meta[k] != case[k] for k in ("id", "rows", "cols", "split")):
            raise ValueError("Shape, formula or train/test mismatch")
        for key in ("cpu_rewards", "gpu_rewards"):
            values = np.asarray(g[key], dtype=float)
            if values.shape != (4,) or not np.all((values >= 0) & (values <= 1)):
                raise ValueError("Expected four finite reward labels per group")
        if g["cpu_s"] < 0 or g["gpu_s"] <= 0 or not math.isfinite(g["cpu_s"] + g["gpu_s"]):
            raise ValueError("Invalid group timing")
        (train if case["split"] == "train" else test).append(g)
    return train, test


def _fit(train, test_meta):
    # Same ridge design in all arms. An unobserved GPU residual contributes zero.
    x = np.array([_features(g["metadata"]) for g in train])
    predict = np.array([_features(m) for m in test_meta]) @ np.linalg.solve(
        x.T @ x + RIDGE * np.eye(x.shape[1]), x.T
    )
    proxy = np.stack([group_advantage(g["cpu_rewards"], STD_FLOOR) for g in train])
    full = np.stack([group_advantage(g["gpu_rewards"], STD_FLOOR) for g in train])
    cpu_s = sum(g["cpu_s"] for g in train)
    gpu_s = np.array([g["gpu_s"] for g in train], dtype=float)
    q = min(1.0, P + cpu_s / gpu_s.sum())
    ids = [g["metadata"]["id"] for g in train]
    coins = np.array([[int.from_bytes(hashlib.sha256(f"gap-launch-v1:{s}:{i}".encode()).digest()[:8], "big")
                       / 2**64 for i in ids] for s in range(MASKS)])
    audit, random = coins < P, coins < q
    corrected = proxy + audit[..., None] * (full - proxy) / P
    ips = random[..., None] * full / q
    fixed = _choose(np.mean([g["gpu_rewards"] for g in train], axis=0))
    actions = {
        "default": DEFAULT, "fixed": fixed, "full": _choose(predict @ full), "proxy": _choose(predict @ proxy),
        "audit": _choose(predict @ corrected), "random": _choose(predict @ ips),
    }
    training = {
        "n": len(train), "cpu_s": float(cpu_s), "gpu_s": float(gpu_s.sum()),
        "p": P, "q": float(q), "audit_expected_s": float(cpu_s + P * gpu_s.sum()),
        "random_expected_s": float(q * gpu_s.sum()), "fixed_warps": panel.WARPS[fixed],
        "proxy_flat_groups": int(np.all(proxy == 0, axis=1).sum()),
    }
    costs = {"audit_groups": audit.sum(axis=1), "random_groups": random.sum(axis=1),
             "audit_s": cpu_s + audit @ gpu_s, "random_s": random @ gpu_s}
    return actions, training, costs


def _summary(rewards, actions, selector):
    scores = {k: v[:, selector] for k, v in rewards.items()}
    arms, paired = {}, {}
    for arm, values in scores.items():
        counts = np.bincount(actions[arm][:, selector].ravel(), minlength=len(panel.WARPS))
        arms[arm] = {"mean_reward": float(values.mean()), "fast_rate": float((values > FAST_REWARD).mean()),
                     "action_counts_by_warps": dict(zip(map(str, panel.WARPS), counts.tolist(), strict=True))}
        if arm != "audit":
            delta = scores["audit"] - values
            paired[f"audit_vs_{arm}"] = {
                "mean_delta": float(delta.mean()), "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()), "losses": int((delta < 0).sum()),
                "masks_ahead": int((delta.mean(axis=1) > 0).sum()),
            }
    return {"test_groups": int(selector.sum()), "masks": MASKS, "arms": arms, "paired": paired}


def analyze(groups):
    """Fit on 96 groups. Only the diagnostic oracle has access to held-out labels at decision time."""
    train, test = _split(groups)
    fitted, training, costs = _fit(train, [g["metadata"] for g in test])
    target = np.array([g["gpu_rewards"] for g in test])
    fitted["oracle"] = _choose(target)
    actions = {k: np.broadcast_to(v, (MASKS, len(test))) for k, v in fitted.items()}
    rewards = {k: target[np.arange(len(test)), v] for k, v in actions.items()}
    means = {k: values.mean(axis=1) for k, values in rewards.items()}
    seeds = [{
        "seed": s, **{k: v[s].item() for k, v in costs.items()},
        "mean_reward": {k: float(v[s]) for k, v in means.items()},
        "delta_vs_default": {k: float(v[s] - means["default"][s]) for k, v in means.items()},
        "warps": {k: "".join(str(panel.WARPS[i]) for i in v[s]) for k, v in actions.items()},
    } for s in range(MASKS)]
    families = np.array([g["family"] for g in test])
    return {
        "training": training, "test_ids": [g["metadata"]["id"] for g in test],
        "overall": _summary(rewards, actions, np.ones(len(test), dtype=bool)),
        "by_family": {f: _summary(rewards, actions, families == f) for f in sorted(panel.HELD)},
        "seeds": seeds,
        "scope": "Four-way launch choice with shape features. Held-out formulas reuse training shapes. "
                 "Mask seeds 0 to 255 reuse the same measurements. Counts pool masks and tasks. "
                 "Costs are expected sums of attributed verifier seconds, capped at full GPU coverage. "
                 "The oracle uses held-out labels. Language-model weights are unchanged.",
    }
