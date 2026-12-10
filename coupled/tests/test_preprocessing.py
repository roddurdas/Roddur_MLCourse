"""Tests for leakage-safe NumPy preprocessing and target transforms."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from coupled_retrieval.data.build_dataset import build_dataset
from coupled_retrieval.data.preprocessing import (
    BoundedLogitTransform,
    DatasetPreprocessor,
    physical_log_prob,
)


@pytest.fixture(scope="module")
def dataset():
    return build_dataset(n_simulations=180, seed=901)


def test_bounded_logit_round_trip_and_bounds() -> None:
    targets = np.array([[0.02, -5.8], [0.25, -4.0], [0.72, -1.2]], dtype=np.float64)
    transform = BoundedLogitTransform.fit(targets, lower=(0.0, -6.0), upper=(1.0, -1.0))
    np.testing.assert_allclose(
        transform.inverse(transform.transform(targets)), targets, atol=1e-12
    )
    boundary = np.array([[0.0, -6.0], [1.0, -1.0]])
    assert np.all(np.isfinite(transform.transform(boundary)))
    inverse_boundary = transform.inverse(transform.transform(boundary))
    assert np.all(inverse_boundary[:, 0] > 0)
    assert np.all(inverse_boundary[:, 0] < 1)
    with pytest.raises(ValueError, match="outside"):
        transform.transform(np.array([[-0.01, -3.0]]))


def test_log_abs_det_jacobian_matches_finite_difference() -> None:
    training = np.array([[0.15, -5.5], [0.4, -3.4], [0.75, -1.5]])
    transform = BoundedLogitTransform.fit(
        training, lower=(0.0, -6.0), upper=(1.0, -1.0)
    )
    point = np.array([[0.37, -2.7]])
    step = 1e-6
    derivatives = []
    for dimension in range(2):
        plus = point.copy()
        minus = point.copy()
        plus[0, dimension] += step
        minus[0, dimension] -= step
        derivative = (
            transform.transform(plus)[0, dimension]
            - transform.transform(minus)[0, dimension]
        ) / (2 * step)
        derivatives.append(derivative)
    expected = np.log(np.abs(derivatives)).sum()
    np.testing.assert_allclose(
        transform.log_abs_det_jacobian(point)[0], expected, rtol=1e-8
    )
    base_log_prob = np.array([-2.5])
    np.testing.assert_allclose(
        physical_log_prob(base_log_prob, point, transform),
        base_log_prob + expected,
    )


def test_preprocessor_fits_training_rows_only(dataset) -> None:
    baseline = DatasetPreprocessor.fit(dataset)
    altered_scalars = dataset.scalar_observations.copy()
    altered_depth = dataset.spectrum_depth_ppm.copy()
    non_train = dataset.split != 0
    altered_scalars[non_train] += 1.0e8
    altered_depth[non_train] += 1.0e9
    altered = replace(
        dataset,
        scalar_observations=altered_scalars,
        spectrum_depth_ppm=altered_depth,
    )
    shifted = DatasetPreprocessor.fit(altered)
    np.testing.assert_array_equal(baseline.scalar_mean, shifted.scalar_mean)
    np.testing.assert_array_equal(baseline.scalar_scale, shifted.scalar_scale)
    np.testing.assert_array_equal(baseline.spectrum_mean, shifted.spectrum_mean)
    np.testing.assert_array_equal(baseline.spectrum_scale, shifted.spectrum_scale)
    np.testing.assert_array_equal(
        baseline.target_transform.mean, shifted.target_transform.mean
    )


def test_nan_and_bad_uncertainty_bins_are_masked_and_zero_filled(dataset) -> None:
    preprocessor = DatasetPreprocessor.fit(dataset)
    scalars = dataset.scalar_observations[:3].copy()
    depth = dataset.spectrum_depth_ppm[:3].copy()
    uncertainty = dataset.spectrum_uncertainty_ppm[:3].copy()
    mask = dataset.spectrum_mask[:3].copy()
    depth[0, 2] = np.nan
    uncertainty[1, 4] = np.nan
    uncertainty[2, 6] = 0.0
    mask[0, 8] = False
    scalar_features, channels, wavelengths, effective = (
        preprocessor.transform_observations(
            scalars,
            depth,
            uncertainty,
            mask,
            dataset.wavelengths_um,
        )
    )
    assert np.all(np.isfinite(scalar_features))
    assert np.all(np.isfinite(channels))
    assert np.all(np.isfinite(wavelengths))
    for row, column in ((0, 2), (1, 4), (2, 6), (0, 8)):
        assert not effective[row, column]
        np.testing.assert_array_equal(channels[row, :2, column], 0.0)
        assert channels[row, 2, column] == 0.0


def test_train_batch_is_standardized_and_has_expected_shapes(dataset) -> None:
    preprocessor = DatasetPreprocessor.fit(dataset)
    train = preprocessor.transform_dataset(dataset, "train")
    n_train = dataset.manifest["split_counts"]["train"]
    assert train.scalar_features.shape == (n_train, 4)
    assert train.spectrum_channels.shape == (n_train, 4, 100)
    assert train.wavelengths.shape == (100,)
    assert train.mask.shape == (n_train, 100)
    assert train.targets.shape == (n_train, 2)
    np.testing.assert_allclose(train.scalar_features.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(train.targets.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        train.spectrum_channels[:, 0].mean(axis=0), 0.0, atol=1e-10
    )
    np.testing.assert_array_equal(train.spectrum_channels[0, 3], train.wavelengths)


def test_preprocessor_json_state_round_trip(dataset) -> None:
    original = DatasetPreprocessor.fit(dataset)
    restored = DatasetPreprocessor.from_dict(original.to_dict())
    original_batch = original.transform_dataset(dataset, "validation")
    restored_batch = restored.transform_dataset(dataset, "validation")
    np.testing.assert_array_equal(
        original_batch.scalar_features, restored_batch.scalar_features
    )
    np.testing.assert_array_equal(
        original_batch.spectrum_channels, restored_batch.spectrum_channels
    )
    np.testing.assert_array_equal(original_batch.targets, restored_batch.targets)
