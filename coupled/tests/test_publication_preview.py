"""Focused tests for deterministic and statistically labeled plot helpers."""

from __future__ import annotations

import numpy as np
import pytest

from coupled_retrieval.inference.publication_preview import (
    highest_density_thresholds,
    pointwise_binomial_band,
    select_truth_anchor_cases,
)


def test_truth_anchor_selection_is_deterministic_and_unique() -> None:
    truth = np.asarray(
        (
            (0.19, -5.05),
            (0.21, -4.95),
            (0.20, -2.02),
            (0.81, -5.02),
            (0.79, -1.98),
        )
    )
    simulation_id = np.asarray((20, 10, 30, 40, 50))
    selected = select_truth_anchor_cases(truth, simulation_id)

    assert [case.simulation_id for case in selected] == [10, 30, 40, 50]
    assert len({case.row for case in selected}) == 4


def test_pointwise_binomial_band_contains_nominal_probability() -> None:
    nominal = np.asarray((0.50, 0.68, 0.90, 0.95))
    lower, upper = pointwise_binomial_band(nominal, 4500)

    assert np.all(lower < nominal)
    assert np.all(upper > nominal)
    assert lower[0] == pytest.approx(0.4853333333)
    assert upper[-1] == pytest.approx(0.9562222222)


def test_highest_density_thresholds_are_nested() -> None:
    x_values = np.linspace(-3.0, 3.0, 101)
    x_grid, y_grid = np.meshgrid(x_values, x_values)
    density = np.exp(-0.5 * (x_grid**2 + y_grid**2))

    threshold_95, threshold_68 = highest_density_thresholds(density)

    assert 0.0 < threshold_95 < threshold_68 < density.max()


@pytest.mark.parametrize("n_cases", (0, -1))
def test_pointwise_binomial_band_rejects_nonpositive_sample_size(
    n_cases: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        pointwise_binomial_band(np.asarray((0.5,)), n_cases)
