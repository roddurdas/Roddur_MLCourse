"""Tests for the deterministic analytic-PoC conditional oracle."""

from __future__ import annotations

import numpy as np
import pytest

from coupled_retrieval.baselines.exact_poc import (
    ConditionalPOCOracle,
    GridPosterior,
)
from coupled_retrieval.data.build_dataset import build_dataset


@pytest.fixture(scope="module")
def oracle_case():
    dataset = build_dataset(n_simulations=24, seed=801)
    return dataset, ConditionalPOCOracle.from_dataset(dataset, 3)


def test_oracle_reproduces_the_dataset_forward_model_at_truth(oracle_case) -> None:
    dataset, oracle = oracle_case
    truth = dataset.targets[3]
    prediction = oracle.predict(truth)

    assert prediction.radius_earth.shape == ()
    assert prediction.depth_ppm.shape == dataset.wavelengths_um.shape
    assert float(prediction.radius_earth) == pytest.approx(
        dataset.scalar_truth[3, 1], rel=2e-14
    )
    np.testing.assert_allclose(
        prediction.depth_ppm,
        dataset.spectrum_noiseless_depth_ppm[3],
        rtol=2e-14,
        atol=2e-10,
    )


def test_likelihood_is_finite_on_support_and_minus_infinity_outside(
    oracle_case,
) -> None:
    dataset, oracle = oracle_case
    truth = dataset.targets[3]
    values = np.array(
        [
            truth,
            [0.5 * oracle.nuisance.solid_mass_fraction, -3.0],
            [-0.01, -3.0],
            [0.2, -7.0],
        ]
    )
    log_likelihood = oracle.log_likelihood(values, chunk_size=2)

    assert np.all(np.isfinite(log_likelihood[:2]))
    assert np.all(np.isneginf(log_likelihood[2:]))
    assert bool(oracle.in_prior_support(truth))
    with pytest.raises(ValueError, match="physical target"):
        oracle.predict(values[2])
    with pytest.raises(ValueError, match="chunk_size"):
        oracle.log_likelihood(truth, chunk_size=0)


def test_grid_posterior_normalizes_and_samples_within_support(oracle_case) -> None:
    _, oracle = oracle_case
    posterior = oracle.evaluate_grid(43, 47, chunk_size=256)

    assert np.sum(posterior.posterior_density) * posterior.cell_area == pytest.approx(
        1.0, abs=2e-13
    )
    assert np.all(np.isfinite(posterior.mean))
    assert np.all(np.linalg.eigvalsh(posterior.covariance) >= -1e-14)
    intervals = posterior.credible_intervals(0.90)
    assert 0.0 <= intervals["f_water"][0] < intervals["f_water"][1]
    assert -6.0 <= intervals["log_X_H2O"][0] < intervals["log_X_H2O"][1] <= -1.0

    first = posterior.sample(2_000, seed=19)
    second = posterior.sample(2_000, seed=19)
    np.testing.assert_array_equal(first, second)
    assert np.all((first[:, 0] >= 0.0) & (first[:, 0] <= 1.0))
    assert np.all((first[:, 1] >= -6.0) & (first[:, 1] <= -1.0))


def test_grid_normalization_matches_a_known_factorized_gaussian() -> None:
    water_edges = np.linspace(0.0, 1.0, 301)
    abundance_edges = np.linspace(-6.0, 0.0, 361)
    water = 0.5 * (water_edges[:-1] + water_edges[1:])
    abundance = 0.5 * (abundance_edges[:-1] + abundance_edges[1:])
    water_mesh, abundance_mesh = np.meshgrid(water, abundance, indexing="ij")
    expected_mean = np.array([0.48, -2.7])
    expected_sigma = np.array([0.09, 0.42])
    log_density = -0.5 * (
        ((water_mesh - expected_mean[0]) / expected_sigma[0]) ** 2
        + ((abundance_mesh - expected_mean[1]) / expected_sigma[1]) ** 2
    )
    posterior = GridPosterior.from_log_components(
        water, abundance, log_density, np.zeros_like(log_density)
    )

    np.testing.assert_allclose(posterior.mean, expected_mean, atol=3e-4)
    np.testing.assert_allclose(
        np.diag(posterior.covariance), expected_sigma**2, atol=3e-4
    )
    assert abs(posterior.covariance[0, 1]) < 1e-12
    intervals = posterior.credible_intervals(0.682689492137)
    np.testing.assert_allclose(
        intervals["f_water"],
        expected_mean[0] + np.array([-1.0, 1.0]) * expected_sigma[0],
        atol=4e-4,
    )
    np.testing.assert_allclose(
        intervals["log_X_H2O"],
        expected_mean[1] + np.array([-1.0, 1.0]) * expected_sigma[1],
        atol=4e-4,
    )


def test_selected_prior_reduces_to_known_beta_times_uniform_when_bounds_are_wide(
    oracle_case,
) -> None:
    _, oracle = oracle_case
    nuisance = oracle.nuisance
    widened = type(nuisance)(
        **{
            **nuisance.__dict__,
            "radius_acceptance_min_earth": 0.1,
            "radius_acceptance_max_earth": 20.0,
        }
    )
    prior_oracle = ConditionalPOCOracle(
        oracle.observation,
        widened,
        log_x_h2o_bounds=oracle.log_x_h2o_bounds,
    )
    prior = prior_oracle.evaluate_prior_grid(500, 300)

    expected = np.array(
        [widened.solid_mass_fraction / 3.0, np.mean(oracle.log_x_h2o_bounds)]
    )
    np.testing.assert_allclose(prior.mean, expected, atol=2e-5)


def test_grid_and_interval_arguments_are_validated(oracle_case) -> None:
    _, oracle = oracle_case
    with pytest.raises(ValueError, match="at least two"):
        oracle.evaluate_grid(1, 10)
    with pytest.raises(ValueError, match="integers"):
        oracle.evaluate_grid(2.5, 10)
    posterior = oracle.evaluate_grid(8, 9)
    with pytest.raises(ValueError, match="strictly between"):
        posterior.credible_intervals(1.0)
    with pytest.raises(ValueError, match="positive"):
        posterior.sample(0)
