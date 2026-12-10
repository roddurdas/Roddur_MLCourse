"""Physics invariants for the explicitly approximate spectrum simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from coupled_retrieval.data.generate_interior_grid import sample_interior_params
from coupled_retrieval.data.generate_spectra import (
    ATOMIC_MASS_UNIT_KG,
    BOLTZMANN_CONSTANT,
    EARTH_MASS_KG,
    EARTH_RADIUS_M,
    GRAVITATIONAL_CONSTANT,
    NoiseModel,
    compute_scale_height_m,
    compute_tp_profile,
    generate_analytic_spectra,
    molecular_templates,
    sample_atmosphere_params,
    setup_petitradtrans,
    wavelength_grid,
)

MOLECULAR_WEIGHTS = {
    "X_H2O": 18.01528,
    "X_CO2": 44.0095,
    "X_CH4": 16.0425,
    "X_N2": 28.0134,
    "X_H2": 2.01588,
    "X_He": 4.002602,
}


def _interior_rows(temperatures: list[float]) -> pd.DataFrame:
    count = len(temperatures)
    return pd.DataFrame(
        {
            "simulation_id": np.arange(count),
            "M_p_true": np.full(count, 5.0),
            "R_p_true": np.full(count, 2.0),
            "T_eq": temperatures,
        }
    )


def _atmosphere_row(
    simulation_id: int,
    *,
    x_h2o: float = 0.01,
    x_co2: float = 0.0,
    x_ch4: float = 0.0,
    log_p_cloud: float = 1.0,
) -> dict[str, float | int | str]:
    trace_sum = x_h2o + x_co2 + x_ch4
    if not 0.0 <= trace_sum <= 1.0:
        raise ValueError("Test atmosphere trace VMRs must sum to [0, 1].")
    x_h2 = 0.85 * (1.0 - trace_sum)
    x_he = 0.15 * (1.0 - trace_sum)
    vmr = {
        "X_H2O": x_h2o,
        "X_CO2": x_co2,
        "X_CH4": x_ch4,
        "X_N2": 0.0,
        "X_H2": x_h2,
        "X_He": x_he,
    }
    mu = sum(vmr[name] * weight for name, weight in MOLECULAR_WEIGHTS.items())
    return {
        "simulation_id": simulation_id,
        "log_X_H2O": -np.inf if x_h2o == 0 else np.log10(x_h2o),
        "log_X_CO2": -np.inf if x_co2 == 0 else np.log10(x_co2),
        "log_X_CH4": -np.inf if x_ch4 == 0 else np.log10(x_ch4),
        "log_P_cloud": log_p_cloud,
        **vmr,
        "X_H2He": x_h2 + x_he,
        "mu_g_mol": mu,
        "atmosphere_class": "primordial_h2he",
        "p_primordial_prior": 1.0,
    }


def _noiseless_spectra(
    interior: pd.DataFrame,
    atmosphere: pd.DataFrame,
    wavelengths: np.ndarray,
) -> np.ndarray:
    batch = generate_analytic_spectra(
        interior,
        atmosphere,
        wavelengths,
        noise_model=NoiseModel(noise_floor_ppm=0.0, photon_noise_ppm_at_1um=0.0),
        seed=1,
    )
    np.testing.assert_array_equal(batch.observed_depth_ppm, batch.noiseless_depth_ppm)
    return batch.noiseless_depth_ppm


def test_wavelength_grid_is_log_spaced_and_validated() -> None:
    wavelengths = wavelength_grid(32, 0.6, 5.3)
    assert wavelengths[0] == pytest.approx(0.6)
    assert wavelengths[-1] == pytest.approx(5.3)
    np.testing.assert_allclose(
        wavelengths[1:] / wavelengths[:-1],
        np.full(31, wavelengths[1] / wavelengths[0]),
        rtol=2e-15,
    )
    with pytest.raises(ValueError, match="at least 8"):
        wavelength_grid(7)
    with pytest.raises(ValueError, match="Expected 0"):
        wavelength_grid(8, 1.0, 1.0)


def test_atmospheric_vmrs_close_and_mean_molecular_weight_is_derived() -> None:
    interior = sample_interior_params(4096, seed=21)
    atmosphere = sample_atmosphere_params(interior, seed=22)
    vmr_names = list(MOLECULAR_WEIGHTS)
    vmr = atmosphere[vmr_names].to_numpy()

    np.testing.assert_allclose(vmr.sum(axis=1), 1.0, atol=3e-16)
    assert np.all(vmr >= 0.0)
    expected_mu = sum(
        atmosphere[name].to_numpy() * weight
        for name, weight in MOLECULAR_WEIGHTS.items()
    )
    np.testing.assert_allclose(atmosphere["mu_g_mol"], expected_mu, rtol=2e-15)
    np.testing.assert_allclose(
        atmosphere["X_H2"] + atmosphere["X_He"], atmosphere["X_H2He"]
    )
    np.testing.assert_allclose(
        atmosphere["X_H2"] / atmosphere["X_H2He"], 0.85, atol=2e-16
    )


def test_class_prior_and_conditional_bulk_support_match_contract() -> None:
    interior = sample_interior_params(4096, seed=101)
    atmosphere = sample_atmosphere_params(interior, seed=102)
    expected_probability = expit((np.log10(interior["f_HHe"]) - np.log10(2e-3)) / 0.45)
    np.testing.assert_allclose(
        atmosphere["p_primordial_prior"], expected_probability, rtol=2e-15
    )

    traces = atmosphere[["X_H2O", "X_CO2", "X_CH4"]].sum(axis=1)
    hhe_share = atmosphere["X_H2He"] / (1.0 - traces)
    primordial = atmosphere["atmosphere_class"] == "primordial_h2he"
    secondary = ~primordial
    assert primordial.any() and secondary.any()
    assert hhe_share[primordial].between(0.70, 0.99, inclusive="both").all()
    assert hhe_share[secondary].between(1e-4, 1e-1, inclusive="both").all()


def test_atmosphere_sampling_is_seed_deterministic() -> None:
    interior = sample_interior_params(128, seed=8)
    first = sample_atmosphere_params(interior, seed=9)
    second = sample_atmosphere_params(interior, seed=9)
    pd.testing.assert_frame_equal(first, second, check_exact=True)


@pytest.mark.parametrize("invalid_f_hhe", [0.0, -1e-3, np.nan, np.inf])
def test_atmosphere_sampling_rejects_invalid_bulk_hhe(
    invalid_f_hhe: float,
) -> None:
    interior = pd.DataFrame({"simulation_id": [0], "f_HHe": [invalid_f_hhe]})
    with pytest.raises(ValueError, match="finite positive"):
        sample_atmosphere_params(interior)


def test_atmosphere_sampling_requires_identifiers_and_valid_bounds() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        sample_atmosphere_params(pd.DataFrame({"f_HHe": [0.01]}))
    interior = pd.DataFrame({"simulation_id": [0], "f_HHe": [0.01]})
    with pytest.raises(ValueError, match="Invalid configured bounds"):
        sample_atmosphere_params(
            interior,
            config={"log_x_h2o_min": -1.0, "log_x_h2o_max": -6.0},
        )


def test_scale_height_matches_definition_and_metamorphic_scalings() -> None:
    base = compute_scale_height_m(
        np.array([1.0]), np.array([1.0]), np.array([288.0]), np.array([28.0])
    )[0]
    gravity = GRAVITATIONAL_CONSTANT * EARTH_MASS_KG / EARTH_RADIUS_M**2
    expected = BOLTZMANN_CONSTANT * 288.0 / (28.0 * ATOMIC_MASS_UNIT_KG * gravity)
    assert base == pytest.approx(expected, rel=2e-15)

    assert compute_scale_height_m([1.0], [1.0], [576.0], [28.0])[0] == pytest.approx(
        2.0 * base
    )
    assert compute_scale_height_m([2.0], [1.0], [288.0], [28.0])[0] == pytest.approx(
        0.5 * base
    )
    assert compute_scale_height_m([1.0], [2.0], [288.0], [28.0])[0] == pytest.approx(
        4.0 * base
    )
    assert compute_scale_height_m([1.0], [1.0], [288.0], [56.0])[0] == pytest.approx(
        0.5 * base
    )
    with pytest.raises(ValueError, match="must be positive"):
        compute_scale_height_m([1.0], [1.0], [0.0], [28.0])


def test_higher_temperature_increases_spectral_modulation() -> None:
    wavelengths = wavelength_grid(300)
    interior = _interior_rows([400.0, 800.0])
    atmosphere = pd.DataFrame(
        [_atmosphere_row(0, x_h2o=0.01), _atmosphere_row(1, x_h2o=0.01)]
    )
    spectra = _noiseless_spectra(interior, atmosphere, wavelengths)
    modulation = np.ptp(spectra, axis=1)

    assert modulation[0] > 0.0
    assert modulation[1] > 1.5 * modulation[0]


def test_removing_water_opacity_removes_the_water_band_contrast() -> None:
    wavelengths = np.linspace(1.25, 1.60, 301)
    interior = _interior_rows([600.0, 600.0])
    atmosphere = pd.DataFrame(
        [_atmosphere_row(0, x_h2o=0.0), _atmosphere_row(1, x_h2o=0.05)]
    )
    spectra = _noiseless_spectra(interior, atmosphere, wavelengths)
    water_template = molecular_templates(wavelengths)["H2O"]
    band = int(np.argmax(water_template))
    continuum = int(np.argmin(water_template))
    contrast = spectra[:, band] - spectra[:, continuum]

    assert contrast[1] > 5.0
    assert contrast[1] > contrast[0] + 5.0


def test_high_cloud_deck_raises_baseline_and_suppresses_features() -> None:
    wavelengths = wavelength_grid(300)
    interior = _interior_rows([600.0, 600.0])
    atmosphere = pd.DataFrame(
        [
            _atmosphere_row(0, x_h2o=0.01, log_p_cloud=1.0),
            _atmosphere_row(1, x_h2o=0.01, log_p_cloud=-5.0),
        ]
    )
    spectra = _noiseless_spectra(interior, atmosphere, wavelengths)

    assert spectra[1].mean() > spectra[0].mean()
    assert np.ptp(spectra[1]) < np.ptp(spectra[0])


def test_noise_is_quadrature_combined_and_scales_with_transits() -> None:
    wavelengths = np.array([1.0, 4.0])
    one = NoiseModel(20.0, 50.0, 1).uncertainties(wavelengths)
    four = NoiseModel(20.0, 50.0, 4).uncertainties(wavelengths)

    np.testing.assert_allclose(one, np.sqrt(20.0**2 + 50.0**2 * wavelengths))
    np.testing.assert_allclose(four, np.sqrt(20.0**2 + 50.0**2 * wavelengths / 4.0))
    assert np.all(four < one)
    assert np.all(four >= 20.0)

    with pytest.raises(ValueError, match="positive values"):
        NoiseModel().uncertainties(np.array([0.0]))
    with pytest.raises(ValueError, match="non-negative"):
        NoiseModel(noise_floor_ppm=-1.0).uncertainties(wavelengths)
    with pytest.raises(ValueError, match="n_transits must be positive"):
        NoiseModel(n_transits=0).uncertainties(wavelengths)


def test_spectral_noise_realization_is_reproducible_and_calibrated() -> None:
    count = 400
    wavelengths = wavelength_grid(64)
    interior = _interior_rows([550.0] * count)
    atmosphere = pd.DataFrame(
        [_atmosphere_row(index, x_h2o=0.01) for index in range(count)]
    )
    model = NoiseModel(20.0, 50.0, 2)
    first = generate_analytic_spectra(
        interior, atmosphere, wavelengths, noise_model=model, seed=2025
    )
    second = generate_analytic_spectra(
        interior, atmosphere, wavelengths, noise_model=model, seed=2025
    )

    np.testing.assert_array_equal(first.observed_depth_ppm, second.observed_depth_ppm)
    standardized = (
        first.observed_depth_ppm - first.noiseless_depth_ppm
    ) / first.uncertainty_ppm
    assert abs(float(standardized.mean())) < 0.03
    assert float(standardized.std(ddof=1)) == pytest.approx(1.0, abs=0.03)


def test_spectrum_generation_checks_alignment_and_stellar_radius() -> None:
    wavelengths = wavelength_grid(16)
    interior = _interior_rows([500.0])
    atmosphere = pd.DataFrame([_atmosphere_row(1)])
    with pytest.raises(ValueError, match="ordering must match"):
        generate_analytic_spectra(interior, atmosphere, wavelengths)

    atmosphere.loc[0, "simulation_id"] = 0
    with pytest.raises(
        ValueError, match="stellar_radius_solar must be finite and positive"
    ):
        generate_analytic_spectra(
            interior, atmosphere, wavelengths, stellar_radius_solar=0.0
        )
    with pytest.raises(ValueError, match="finite positive grid"):
        generate_analytic_spectra(interior, atmosphere, np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError, match="finite and positive"):
        generate_analytic_spectra(
            interior, atmosphere, wavelengths, stellar_radius_solar=np.inf
        )
    with pytest.raises(ValueError, match="Missing simulator columns"):
        generate_analytic_spectra(
            interior.drop(columns="T_eq"), atmosphere, wavelengths
        )


def test_guillot_profile_uses_documented_cgs_and_bar_units() -> None:
    pressure = np.geomspace(1.0e-6, 100.0, 80)
    gravity = 1_200.0
    temperature = compute_tp_profile(
        700.0,
        0.01,
        0.8,
        pressure,
        gravity,
        intrinsic_temperature_k=120.0,
    )
    tau = 0.01 * pressure * 1.0e6 / gravity
    root_three = np.sqrt(3.0)
    irradiation = 700.0 * np.sqrt(2.0)
    expected = (
        0.75 * 120.0**4 * (2.0 / 3.0 + tau)
        + 0.75
        * irradiation**4
        * 0.25
        * (
            2.0 / 3.0
            + 1.0 / (0.8 * root_three)
            + (0.8 / root_three - 1.0 / (0.8 * root_three))
            * np.exp(-0.8 * tau * root_three)
        )
    ) ** 0.25

    np.testing.assert_allclose(temperature, expected, rtol=2e-15)
    assert temperature.shape == pressure.shape
    assert np.all(np.isfinite(temperature))
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_tp_profile(700.0, 0.01, 0.8, pressure[::-1], gravity)
    with pytest.raises(ValueError, match="must be positive"):
        compute_tp_profile(700.0, 0.0, 0.8, pressure, gravity)


def test_petitradtrans_setup_requires_qualified_species_and_explicit_data(
    tmp_path,
) -> None:
    wavelengths = wavelength_grid(10)
    with pytest.raises(ValueError, match="fully qualified"):
        setup_petitradtrans(
            wavelengths,
            ["H2O"],
            path_input_data=tmp_path,
        )
    with pytest.raises(FileNotFoundError, match="input-data directory"):
        setup_petitradtrans(
            wavelengths,
            ["H2O-NatAbund__POKAZATEL.R1000_0.3-50mu"],
            path_input_data=tmp_path / "not-downloaded",
        )
