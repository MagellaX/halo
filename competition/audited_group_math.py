"""Exact four-rollout reward marginalization and group-audit reference math.

This reference covers Halo's complete-group, group-std-normalized reward
advantage with no other reward terms. The joint support can represent
correlated verifier outcomes; independent Bernoulli marginals are insufficient
when sibling rollouts share a hidden cause.
"""

import numpy as np

STD_EPS = 1e-4  # halo.trainers.grpo.objective.advantages.STD_EPS


def group_advantage(rewards: np.ndarray, std_floor: float = 0.0) -> np.ndarray:
    """Halo's group-scaled advantage, optionally bounding near-tie amplification."""
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or len(rewards) < 2 or not np.all(np.isfinite(rewards)):
        raise ValueError("rewards must be a finite vector with at least two members")
    if not np.isfinite(std_floor) or std_floor < 0:
        raise ValueError("std_floor must be finite and nonnegative")
    return (rewards - rewards.mean()) / (max(float(rewards.std(ddof=1)), std_floor) + STD_EPS)


def marginalized_advantage(outcomes: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """E[A(R)] under a joint distribution over full group reward vectors."""
    outcomes = np.asarray(outcomes, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if outcomes.ndim != 2 or outcomes.shape[1] < 2 or probabilities.shape != (len(outcomes),):
        raise ValueError("outcomes must be [support, group] and probabilities [support]")
    if not np.all(np.isfinite(outcomes)) or not np.all(np.isfinite(probabilities)):
        raise ValueError("outcomes and probabilities must be finite")
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-10):
        raise ValueError("probabilities must form a distribution")
    return probabilities @ np.stack([group_advantage(row) for row in outcomes])


def audit_corrected_advantage(proxy: np.ndarray, verified: np.ndarray, audited: bool, audit_probability: float):
    """Group-level Horvitz-Thompson correction for an entire reward advantage."""
    if not 0 < audit_probability <= 1:
        raise ValueError("audit_probability must be in (0, 1]")
    proxy = np.asarray(proxy, dtype=np.float64)
    verified = np.asarray(verified, dtype=np.float64)
    if proxy.shape != verified.shape:
        raise ValueError("proxy and verified advantages must have the same shape")
    return proxy + (float(audited) / audit_probability) * (verified - proxy)


def first_token_score_gram(token_ids: np.ndarray, policy: np.ndarray) -> np.ndarray:
    """Inner products of full-vocabulary next-token logit score vectors."""
    token_ids = np.asarray(token_ids, dtype=np.int64)
    policy = np.asarray(policy, dtype=np.float64)
    if token_ids.ndim != 1 or policy.ndim != 1 or np.any(token_ids < 0) or np.any(token_ids >= len(policy)):
        raise ValueError("invalid token IDs or policy shape")
    if np.any(policy < 0) or not np.isclose(policy.sum(), 1, atol=1e-6):
        raise ValueError("policy must be a probability distribution")
    return (token_ids[:, None] == token_ids[None, :]).astype(float) - policy[token_ids, None] - policy[
        None, token_ids
    ] + np.square(policy).sum()


def conditional_audit_mse(
    verified: np.ndarray, proxy: np.ndarray, score_gram: np.ndarray, audit_probability: float
) -> float:
    """Exact audit-randomness MSE in first-token logit-gradient space for one realized group."""
    if not 0 < audit_probability <= 1:
        raise ValueError("audit_probability must be in (0, 1]")
    difference = np.asarray(verified, dtype=np.float64) - np.asarray(proxy, dtype=np.float64)
    gram = np.asarray(score_gram, dtype=np.float64)
    if difference.ndim != 1 or gram.shape != (len(difference), len(difference)):
        raise ValueError("gradient score Gram matrix must match the group")
    return float((1 - audit_probability) / audit_probability * difference @ gram @ difference / len(difference) ** 2)
