"""Tests for deterministic dataset assembly and safe persistence."""

from __future__ import annotations

import json

import numpy as np
import pytest

from coupled_retrieval.data.build_dataset import (
    NUISANCE_NAMES,
    SCALAR_OBSERVATION_NAMES,
    SPLIT_CODES,
    TARGET_NAMES,
    assign_split_codes,
    build_dataset,
    load_dataset,
    save_dataset,
)


@pytest.fixture(scope="module")
def small_dataset():
    """Create one moderately sized deterministic dataset for structural tests."""

    return build_dataset(n_simulations=240, seed=1123)


def test_build_dataset_preserves_truth_and_enforces_radius(small_dataset) -> None:
    bundle = small_dataset
    bundle.validate()
    assert bundle.targets.shape == (240, len(TARGET_NAMES))
    assert bundle.scalar_observations.shape == (
        240,
        len(SCALAR_OBSERVATION_NAMES),
    )
    assert bundle.nuisance.shape == (240, len(NUISANCE_NAMES))
    assert bundle.spectrum_depth_ppm.shape == (240, 100)
    assert bundle.spectrum_noiseless_depth_ppm.shape == (240, 100)
    assert bundle.spectrum_uncertainty_ppm.shape == (240, 100)
    assert np.all(bundle.spectrum_mask)
    np.testing.assert_allclose(
        bundle.targets[:, 0] + bundle.nuisance[:, :3].sum(axis=1),
        1.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        bundle.nuisance[:, 11:17].sum(axis=1),
        1.0,
        atol=1e-12,
    )

    radius_min, radius_max = bundle.manifest["sampling"][
        "radius_acceptance_range_earth"
    ]
    assert np.all(bundle.scalar_truth[:, 1] >= radius_min)
    assert np.all(bundle.scalar_truth[:, 1] <= radius_max)
    assert bundle.manifest["sampling"]["candidates_examined"] >= 240
    assert np.unique(bundle.simulation_id).size == 240


def test_observation_schema_has_no_truth_derived_uncertainty_leakage(
    small_dataset,
) -> None:
    scalars = small_dataset.scalar_observations
    assert tuple(small_dataset.manifest["scalar_observation_names"]) == (
        "M_obs",
        "R_obs",
        "ln_fractional_sigma_M",
        "ln_fractional_sigma_R",
    )
    assert np.std(scalars[:, 0]) > 0.1
    assert np.std(scalars[:, 1]) > 0.01
    expected = np.array([0.05, 0.02])
    np.testing.assert_allclose(
        np.exp(scalars[:, 2:]), np.broadcast_to(expected, scalars[:, 2:].shape)
    )
    # The physical-unit errors remain available to the Gaussian likelihood,
    # but are deliberately not network features because sigma=true/SNR here.
    assert np.std(small_dataset.scalar_uncertainties[:, 0]) > 0
    assert np.std(small_dataset.scalar_uncertainties[:, 1]) > 0


def test_dataset_generation_is_reproducible() -> None:
    first = build_dataset(n_simulations=96, seed=73)
    second = build_dataset(n_simulations=96, seed=73)
    for name, first_array in first.arrays().items():
        np.testing.assert_array_equal(first_array, second.arrays()[name])
    assert first.manifest == second.manifest


def test_exact_70_15_15_splits_are_disjoint_and_do_not_reindex_ids() -> None:
    ids = np.arange(10_000, dtype=np.int64) * 3 + 11
    codes = assign_split_codes(ids, 0.70, 0.15, 0.15, seed=19)
    counts = [np.count_nonzero(codes == code) for code in SPLIT_CODES.values()]
    assert counts == [7000, 1500, 1500]
    split_sets = [set(ids[codes == code]) for code in SPLIT_CODES.values()]
    assert split_sets[0].isdisjoint(split_sets[1])
    assert split_sets[0].isdisjoint(split_sets[2])
    assert split_sets[1].isdisjoint(split_sets[2])
    assert set.union(*split_sets) == set(ids)


def test_safe_npz_round_trip_and_checksum(tmp_path, small_dataset) -> None:
    artifacts = save_dataset(small_dataset, tmp_path / "poc_dataset")
    assert artifacts.archive.suffix == ".npz"
    assert len(artifacts.sha256) == 64
    manifest = json.loads(artifacts.manifest.read_text(encoding="utf-8"))
    assert manifest["archive_sha256"] == artifacts.sha256
    assert manifest["n_simulations"] == 240

    with np.load(artifacts.archive, allow_pickle=False) as raw:
        assert all(raw[name].dtype.kind != "O" for name in raw.files)
    restored = load_dataset(artifacts.archive)
    for name, expected in small_dataset.arrays().items():
        np.testing.assert_array_equal(restored.arrays()[name], expected)

    artifacts.checksum.write_text("0" * 64 + "  poc_dataset.npz\n", encoding="ascii")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset(artifacts.archive)


def test_invalid_split_fraction_is_rejected() -> None:
    with pytest.raises(ValueError, match="sum"):
        assign_split_codes(np.arange(20), 0.7, 0.2, 0.2, seed=1)
