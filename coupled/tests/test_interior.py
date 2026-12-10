"""Deterministic and metamorphic tests for the analytic interior surrogate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coupled_retrieval.data.generate_interior_grid import (
    COMPOSITION_COLUMNS,
    add_observational_noise,
    compute_mass_radius,
    pure_component_radius,
    sample_interior_params,
)


def _interior_row(
    *,
    mass: float = 5.0,
    f_hhe: float = 0.05,
    flux: float = 1.0,
    age: float = 5.0,
) -> dict[str, float]:
    """Build one valid row while preserving a fixed refractory composition."""

    solid = 1.0 - f_hhe
    return {
        "simulation_id": 0,
        "M_p_true": mass,
        "f_iron": 0.32 * solid,
        "f_rock": 0.68 * solid,
        "f_water": 0.0,
        "f_HHe": f_hhe,
        "T_eq": 278.5 * flux**0.25,
        "incident_flux_earth": flux,
        "age_gyr": age,
    }


def test_sampled_simplex_closes_and_respects_prior_support() -> None:
    samples = sample_interior_params(2048, seed=31415)
    fractions = samples.loc[:, COMPOSITION_COLUMNS].to_numpy()

    np.testing.assert_allclose(fractions.sum(axis=1), 1.0, atol=2e-15)
    assert np.all(fractions >= 0.0)
    assert samples["M_p_true"].between(1.0, 8.0, inclusive="both").all()
    assert samples["f_HHe"].between(1e-4, 0.20, inclusive="both").all()
    assert samples["T_eq"].between(200.0, 1200.0, inclusive="both").all()
    assert samples["age_gyr"].between(1.0, 10.0, inclusive="both").all()

    expected_flux = np.power(samples["T_eq"].to_numpy() / 278.5, 4)
    np.testing.assert_allclose(samples["incident_flux_earth"], expected_flux)


def test_sampling_is_reproducible_for_a_fixed_seed() -> None:
    first = sample_interior_params(64, seed=7)
    second = sample_interior_params(64, seed=7)
    pd.testing.assert_frame_equal(first, second, check_exact=True)


@pytest.mark.parametrize(
    ("component", "coefficient", "exponent"),
    [
        ("iron", 0.977, 0.297),
        ("rock", 1.007, 0.275),
        ("water", 1.410, 0.380),
    ],
)
def test_pure_component_endpoints_match_declared_surrogates(
    component: str, coefficient: float, exponent: float
) -> None:
    masses = np.array([1.0, 8.0])
    expected = coefficient * masses**exponent
    radii = pure_component_radius(masses, component)

    np.testing.assert_allclose(radii, expected, rtol=2e-15)
    assert radii[1] > radii[0]


@pytest.mark.parametrize("component", ["iron", "rock", "water"])
def test_volume_mixture_recovers_each_solid_endpoint(component: str) -> None:
    f_hhe = 1e-4
    solid = 1.0 - f_hhe
    row = _interior_row(mass=3.0, f_hhe=f_hhe)
    row.update({"f_iron": 0.0, "f_rock": 0.0, "f_water": 0.0})
    row[f"f_{component}"] = solid

    result = compute_mass_radius(pd.DataFrame([row])).iloc[0]
    expected = pure_component_radius(3.0 * solid, component)
    assert result["R_core_true"] == pytest.approx(float(expected), rel=2e-15)
    assert result["R_p_true"] == pytest.approx(
        result["R_core_true"] + result["R_env_true"], rel=2e-15
    )


def test_lopez_fortney_normalization_and_power_law_behavior() -> None:
    canonical = compute_mass_radius(pd.DataFrame([_interior_row(mass=1.0)])).iloc[0]
    assert canonical["R_env_true"] == pytest.approx(2.06, rel=2e-15)

    rows = [
        _interior_row(),
        _interior_row(f_hhe=0.10),
        _interior_row(mass=8.0),
        _interior_row(flux=100.0),
        _interior_row(age=10.0),
    ]
    envelope = compute_mass_radius(pd.DataFrame(rows))["R_env_true"].to_numpy()

    assert envelope[1] > envelope[0]  # more H/He inflates the envelope
    assert envelope[2] < envelope[0]  # fit has M^-0.21 dependence
    assert envelope[3] > envelope[0]  # irradiation weakly inflates it
    assert envelope[4] < envelope[0]  # older envelopes contract

    expected = (
        2.06 * 5.0**-0.21 * (0.10 / 0.05) ** 0.59 * 100.0**0.044 * (10.0 / 5.0) ** -0.18
    )
    combined = compute_mass_radius(
        pd.DataFrame([_interior_row(f_hhe=0.10, flux=100.0, age=10.0)])
    )
    assert combined.loc[0, "R_env_true"] == pytest.approx(expected, rel=2e-15)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda row: row.update({"f_rock": row["f_rock"] + 0.01}), "sum to one"),
        (
            lambda row: row.update({"f_water": -0.01, "f_rock": row["f_rock"] + 0.01}),
            "non-negative",
        ),
        (lambda row: row.update({"M_p_true": 0.99}), "requires 1 <= M"),
        (
            lambda row: row.update({"f_HHe": 5e-5, "f_rock": row["f_rock"] + 0.04995}),
            "requires 0.0001",
        ),
    ],
)
def test_invalid_interior_rows_fail_informatively(mutator, message: str) -> None:
    row = _interior_row()
    mutator(row)
    with pytest.raises(ValueError, match=message):
        compute_mass_radius(pd.DataFrame([row]))


def test_public_functions_reject_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="positive"):
        sample_interior_params(0)
    with pytest.raises(ValueError, match="mass_min_earth < mass_max_earth"):
        sample_interior_params(2, config={"mass_min_earth": 8.0, "mass_max_earth": 1.0})
    with pytest.raises(ValueError, match="1--20 Earth-mass fit domain"):
        sample_interior_params(2, config={"mass_min_earth": 0.5})
    with pytest.raises(ValueError, match="0.0001--0.20 fit domain"):
        sample_interior_params(2, config={"mass_fraction_hhe_max": 0.5})
    with pytest.raises(ValueError, match="Unknown component"):
        pure_component_radius(1.0, "unobtainium")
    with pytest.raises(ValueError, match="finite and positive"):
        pure_component_radius(np.array([1.0, np.nan]), "rock")
    with pytest.raises(ValueError, match="missing required columns"):
        compute_mass_radius(pd.DataFrame({"M_p_true": [1.0]}))
    with pytest.raises(ValueError, match="SNR values must be positive"):
        add_observational_noise(
            pd.DataFrame({"M_p_true": [1.0], "R_p_true": [1.0]}), snr_M=0.0
        )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("M_p_true", np.nan, "requires 1 <= M"),
        ("incident_flux_earth", np.nan, "finite and positive"),
        ("age_gyr", np.inf, "finite and positive"),
    ],
)
def test_nonfinite_physical_inputs_are_rejected(
    column: str, value: float, message: str
) -> None:
    row = _interior_row()
    row[column] = value
    with pytest.raises(ValueError, match=message):
        compute_mass_radius(pd.DataFrame([row]))


def test_observational_noise_keeps_truth_and_is_seed_deterministic() -> None:
    truth = compute_mass_radius(pd.DataFrame([_interior_row(), _interior_row()]))
    first = add_observational_noise(truth, snr_M=20.0, snr_R=50.0, seed=9)
    second = add_observational_noise(truth, snr_M=20.0, snr_R=50.0, seed=9)

    pd.testing.assert_frame_equal(first, second, check_exact=True)
    np.testing.assert_array_equal(first["M_p_true"], truth["M_p_true"])
    np.testing.assert_array_equal(first["R_p_true"], truth["R_p_true"])
    np.testing.assert_allclose(first["sigma_M"], truth["M_p_true"] / 20.0)
    np.testing.assert_allclose(first["sigma_R"], truth["R_p_true"] / 50.0)
