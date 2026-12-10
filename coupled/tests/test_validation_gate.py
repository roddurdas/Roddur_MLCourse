"""Regression tests for the declared joint PoC decision rule."""

from __future__ import annotations

import numpy as np

from coupled_retrieval.validation.evaluate_poc import evaluate_gate


def test_gate_requires_contraction_in_every_target() -> None:
    generator = np.random.default_rng(314)
    n_cases = 80
    n_draws = 200
    truth = np.column_stack(
        (
            generator.uniform(0.45, 0.55, n_cases),
            generator.uniform(-3.75, -3.25, n_cases),
        )
    )
    samples = np.empty((n_cases, n_draws, 2))
    samples[..., 0] = np.clip(
        truth[:, None, 0] + generator.normal(0.0, 0.02, (n_cases, n_draws)),
        0.0,
        1.0,
    )
    samples[..., 1] = generator.uniform(-6.0, -1.0, (n_cases, n_draws))
    training = np.column_stack(
        (
            generator.uniform(0.1, 0.9, 500),
            generator.uniform(-4.0, -3.0, 500),
        )
    )

    decision = evaluate_gate(
        samples,
        truth,
        training,
        test_nll_transformed=1.0,
        coverage_levels=(0.68,),
        coverage_tolerance=1.0,
        minimum_mae_improvement_fraction=-10.0,
    )

    assert decision.contraction[0] > 0
    assert decision.contraction[1] < 0
    assert not decision.has_positive_contraction
    assert not decision.passed
