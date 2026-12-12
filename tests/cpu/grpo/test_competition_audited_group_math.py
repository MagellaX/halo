import itertools

import numpy as np
import pytest

from competition.audited_group_math import (
    audit_corrected_advantage,
    conditional_audit_mse,
    first_token_score_gram,
    group_advantage,
    marginalized_advantage,
)


def test_joint_marginalization_includes_tied_outcomes_and_differs_from_point_proxy():
    outcomes = np.array(list(itertools.product((0, 1), repeat=4)), dtype=float)
    p = np.array([0.15, 0.35, 0.7, 0.85])
    weights = np.prod(np.where(outcomes, p, 1 - p), axis=1)
    exact = marginalized_advantage(outcomes, weights)
    manual = sum(w * group_advantage(row) for w, row in zip(weights, outcomes, strict=True))
    np.testing.assert_allclose(exact, manual, rtol=0, atol=1e-12)
    assert np.linalg.norm(exact - group_advantage(p)) > 0.05
    np.testing.assert_array_equal(group_advantage(np.zeros(4)), np.zeros(4))
    np.testing.assert_array_equal(group_advantage(np.ones(4)), np.zeros(4))


def test_audit_correction_expectation_and_logit_gradient_mse():
    verified = group_advantage(np.array([1, 0, 1, 0]))
    proxy = group_advantage(np.array([0.7, 0.2, 0.8, 0.3]))
    audit_probability = 0.25
    expected = (1 - audit_probability) * audit_corrected_advantage(
        proxy, verified, False, audit_probability
    ) + audit_probability * audit_corrected_advantage(proxy, verified, True, audit_probability)
    np.testing.assert_allclose(expected, verified, rtol=0, atol=1e-12)

    policy = np.array([0.15, 0.35, 0.2, 0.3])
    tokens = np.array([0, 1, 2, 1])
    scores = np.eye(len(policy))[tokens] - policy
    gram = first_token_score_gram(tokens, policy)
    np.testing.assert_allclose(gram, scores @ scores.T, rtol=0, atol=1e-12)
    full_gradient = verified @ scores / 4
    no_audit = proxy @ scores / 4
    yes_audit = audit_corrected_advantage(proxy, verified, True, audit_probability) @ scores / 4
    manual_mse = (1 - audit_probability) * np.square(no_audit - full_gradient).sum() + audit_probability * np.square(
        yes_audit - full_gradient
    ).sum()
    assert conditional_audit_mse(verified, proxy, gram, audit_probability) == pytest.approx(manual_mse)


def test_joint_and_independent_outcome_models_differ_with_shared_cause():
    outcomes = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)
    joint = marginalized_advantage(outcomes, np.array([0.6, 0.4]))
    marginals = np.array([0.6, 0.6, 0.4, 0.4])
    independent = np.array(list(itertools.product((0, 1), repeat=4)), dtype=float)
    weights = np.prod(np.where(independent, marginals, 1 - marginals), axis=1)
    assert not np.allclose(joint, marginalized_advantage(independent, weights), atol=1e-3)


def test_std_floor_damps_near_ties_without_changing_clear_correctness_order():
    near_tie = np.array([0.2500, 0.2505, 0.2498, 0.2502])
    floored = group_advantage(near_tie, std_floor=0.01)
    assert max(abs(floored)) < 0.05
    assert max(abs(group_advantage(near_tie))) > 0.5
    clear = np.array([0.25, 0.0, 0.25, 0.0])
    np.testing.assert_allclose(group_advantage(clear, std_floor=0.01), group_advantage(clear))
    with pytest.raises(ValueError, match="std_floor"):
        group_advantage(clear, std_floor=-0.01)
