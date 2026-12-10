"""Transmission-spectrum simulators for staged model development.

The analytic simulator encodes scale-height physics and broad molecular bands,
but its Gaussian templates are *not* opacity calculations. It exists solely to
test whether the statistical pipeline can recover a known joint posterior. A
petitRADTRANS adapter will replace it after the proof-of-concept gate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import exp1, expit
from scipy.stats import qmc

from coupled_retrieval.data.petitradtrans_adapter import (
    compute_tp_profile as compute_tp_profile,
)
from coupled_retrieval.data.petitradtrans_adapter import (
    setup_petitradtrans as setup_petitradtrans,
)

EARTH_MASS_KG = 5.9722e24
EARTH_RADIUS_M = 6.371e6
SOLAR_RADIUS_M = 6.957e8
GRAVITATIONAL_CONSTANT = 6.67430e-11
BOLTZMANN_CONSTANT = 1.380649e-23
ATOMIC_MASS_UNIT_KG = 1.66053906660e-27


@dataclass(frozen=True)
class NoiseModel:
    """Simple JWST-like independent-bin uncertainty model.

    Attributes:
        noise_floor_ppm: Wavelength-independent systematic floor.
        photon_noise_ppm_at_1um: Photon term at one micron and one transit.
        n_transits: Number of statistically independent transits.
    """

    noise_floor_ppm: float = 20.0
    photon_noise_ppm_at_1um: float = 50.0
    n_transits: int = 1

    def uncertainties(self, wavelengths_um: np.ndarray) -> np.ndarray:
        """Return quadrature-combined one-sigma uncertainty per bin.

        Args:
            wavelengths_um: Positive wavelengths in microns.

        Returns:
            Uncertainties in parts per million.
        """

        wavelengths = np.asarray(wavelengths_um, dtype=float)
        if np.any(~np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
            raise ValueError("wavelengths_um must contain finite positive values.")
        if self.noise_floor_ppm < 0 or self.photon_noise_ppm_at_1um < 0:
            raise ValueError("Noise amplitudes must be non-negative.")
        if self.n_transits <= 0:
            raise ValueError(f"n_transits must be positive, got {self.n_transits}.")
        photon = (
            self.photon_noise_ppm_at_1um
            * np.sqrt(wavelengths)
            / np.sqrt(self.n_transits)
        )
        return np.sqrt(self.noise_floor_ppm**2 + photon**2)


@dataclass(frozen=True)
class SpectrumBatch:
    """Noiseless and noisy spectra sharing a fixed wavelength grid."""

    wavelengths_um: np.ndarray
    noiseless_depth_ppm: np.ndarray
    observed_depth_ppm: np.ndarray
    uncertainty_ppm: np.ndarray


def wavelength_grid(
    n_wavelengths: int = 100,
    wavelength_min_um: float = 0.6,
    wavelength_max_um: float = 5.3,
) -> np.ndarray:
    """Construct a log-spaced wavelength grid in microns.

    Args:
        n_wavelengths: Number of bin centers.
        wavelength_min_um: Lower positive boundary.
        wavelength_max_um: Upper boundary.

    Returns:
        One-dimensional wavelength array.
    """

    if n_wavelengths < 8:
        raise ValueError(f"n_wavelengths must be at least 8, got {n_wavelengths}.")
    if wavelength_min_um <= 0 or wavelength_min_um >= wavelength_max_um:
        raise ValueError(
            "Expected 0 < wavelength_min_um < wavelength_max_um, got "
            f"{wavelength_min_um} and {wavelength_max_um}."
        )
    return np.geomspace(wavelength_min_um, wavelength_max_um, n_wavelengths)


def _linear_lhs(unit: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return lower + unit * (upper - lower)


def sample_atmosphere_params(
    interior: pd.DataFrame,
    seed: int = 43,
    config: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Sample trace absorbers/clouds and derive a closed bulk composition.

    A latent atmosphere class is drawn between a primordial H2/He branch and a
    high-molecular-weight secondary branch. The probability of the primordial
    class depends smoothly on the bulk H/He mass fraction. This is an explicit
    conditional *coupling prior*, not a formation-theory result, and must be
    varied in sensitivity studies. H2 and He remain separate VMRs; all unused
    bulk composition is assigned to N2.

    Args:
        interior: Interior frame containing ``f_HHe``.
        seed: Scrambled Latin-hypercube seed.
        config: Optional prior-limit overrides.

    Returns:
        Atmospheric parameters with exactly closed VMRs and derived mean
        molecular weight.
    """

    required_interior = {"simulation_id", "f_HHe"}
    missing = sorted(required_interior.difference(interior.columns))
    if missing:
        raise ValueError(f"Interior frame is missing required columns: {missing}.")
    f_hhe_input = interior["f_HHe"].to_numpy(dtype=float)
    if np.any(~np.isfinite(f_hhe_input)) or np.any(f_hhe_input <= 0):
        raise ValueError("f_HHe must contain finite positive values.")
    defaults = {
        "log_x_h2o_min": -6.0,
        "log_x_h2o_max": -1.0,
        "log_x_co2_min": -8.0,
        "log_x_co2_max": -2.0,
        "log_x_ch4_min": -8.0,
        "log_x_ch4_max": -2.0,
        "log_cloud_pressure_min_bar": -5.0,
        "log_cloud_pressure_max_bar": 1.0,
    }
    if config is not None:
        defaults.update(
            {key: float(value) for key, value in config.items() if key in defaults}
        )
    for stem in ("log_x_h2o", "log_x_co2", "log_x_ch4", "log_cloud_pressure"):
        if (
            defaults[f"{stem}_min" + ("_bar" if stem == "log_cloud_pressure" else "")]
            >= defaults[
                f"{stem}_max" + ("_bar" if stem == "log_cloud_pressure" else "")
            ]
        ):
            raise ValueError(f"Invalid configured bounds for {stem}.")

    count = len(interior)
    unit = qmc.LatinHypercube(d=6, seed=seed).random(count)
    log_h2o = _linear_lhs(
        unit[:, 0], defaults["log_x_h2o_min"], defaults["log_x_h2o_max"]
    )
    log_co2 = _linear_lhs(
        unit[:, 1], defaults["log_x_co2_min"], defaults["log_x_co2_max"]
    )
    log_ch4 = _linear_lhs(
        unit[:, 2], defaults["log_x_ch4_min"], defaults["log_x_ch4_max"]
    )
    log_cloud = _linear_lhs(
        unit[:, 3],
        defaults["log_cloud_pressure_min_bar"],
        defaults["log_cloud_pressure_max_bar"],
    )
    trace = np.column_stack(
        [np.power(10.0, log_h2o), np.power(10.0, log_co2), np.power(10.0, log_ch4)]
    )
    trace_sum = trace.sum(axis=1)
    if np.any(trace_sum >= 1.0):
        raise ValueError("Trace-gas priors produced VMR sum >= 1; tighten the limits.")

    f_hhe = f_hhe_input
    # The midpoint (2e-3 by mass) and 0.45-dex width deliberately soften the
    # arbitrary threshold in the original prompt while exposing the model class.
    primordial_probability = expit((np.log10(f_hhe) - np.log10(2e-3)) / 0.45)
    is_primordial = unit[:, 4] < primordial_probability
    primordial_share = 0.70 + 0.29 * unit[:, 5]
    secondary_share = np.power(10.0, -4.0 + 3.0 * unit[:, 5])
    hhe_share_of_bulk = np.where(is_primordial, primordial_share, secondary_share)
    available_bulk = 1.0 - trace_sum
    x_hhe = available_bulk * hhe_share_of_bulk
    x_n2 = available_bulk - x_hhe
    # A fixed 0.85:0.15 H2:He number ratio is a PoC convention. The separate
    # columns prevent the aggregate label from leaking into a pRT species list.
    x_h2 = 0.85 * x_hhe
    x_he = 0.15 * x_hhe
    vmr = np.column_stack([trace, x_n2, x_h2, x_he])
    molecular_weights = np.array(
        [18.01528, 44.0095, 16.0425, 28.0134, 2.01588, 4.002602]
    )
    mean_molecular_weight = vmr @ molecular_weights

    return pd.DataFrame(
        {
            "simulation_id": interior["simulation_id"].to_numpy(copy=True),
            "log_X_H2O": log_h2o,
            "log_X_CO2": log_co2,
            "log_X_CH4": log_ch4,
            "log_P_cloud": log_cloud,
            "X_H2O": trace[:, 0],
            "X_CO2": trace[:, 1],
            "X_CH4": trace[:, 2],
            "X_N2": x_n2,
            "X_H2": x_h2,
            "X_He": x_he,
            "X_H2He": x_hhe,
            "mu_g_mol": mean_molecular_weight,
            "atmosphere_class": np.where(
                is_primordial, "primordial_h2he", "secondary_n2"
            ),
            "p_primordial_prior": primordial_probability,
        }
    )


def _gaussian_template(
    wavelengths_um: np.ndarray, bands: Sequence[tuple[float, float, float]]
) -> np.ndarray:
    template = np.zeros_like(wavelengths_um, dtype=float)
    for center, width, strength in bands:
        template += strength * np.exp(-0.5 * ((wavelengths_um - center) / width) ** 2)
    maximum = template.max()
    return template / maximum if maximum > 0 else template


def molecular_templates(wavelengths_um: np.ndarray) -> dict[str, np.ndarray]:
    """Return broad-band Gaussian proxies for three absorbers.

    Args:
        wavelengths_um: Wavelength centers in microns.

    Returns:
        Mapping from molecule to a unit-normalized template.

    Notes:
        Band centers are qualitative near-infrared features. Widths and relative
        strengths are deliberately low fidelity and must never be interpreted as
        line lists, cross-sections, or abundance measurements.
    """

    wavelengths = np.asarray(wavelengths_um, dtype=float)
    return {
        "H2O": _gaussian_template(
            wavelengths,
            (
                (0.94, 0.06, 0.45),
                (1.15, 0.08, 0.55),
                (1.40, 0.11, 1.00),
                (1.90, 0.15, 0.85),
                (2.70, 0.22, 1.00),
            ),
        ),
        "CO2": _gaussian_template(
            wavelengths, ((2.00, 0.10, 0.20), (2.75, 0.13, 0.45), (4.30, 0.17, 1.0))
        ),
        "CH4": _gaussian_template(
            wavelengths,
            (
                (1.15, 0.07, 0.25),
                (1.67, 0.11, 0.55),
                (2.30, 0.14, 0.7),
                (3.30, 0.18, 1.0),
            ),
        ),
    }


def compute_scale_height_m(
    mass_earth: np.ndarray,
    radius_earth: np.ndarray,
    temperature_k: np.ndarray,
    mean_molecular_weight: np.ndarray,
) -> np.ndarray:
    """Compute isothermal pressure scale height in metres.

    Args:
        mass_earth: Planet mass in Earth masses.
        radius_earth: Reference radius in Earth radii.
        temperature_k: Atmospheric temperature in kelvin.
        mean_molecular_weight: Mean molecular weight in g/mol (numerically amu).

    Returns:
        Pressure scale height in metres.
    """

    mass = np.asarray(mass_earth, dtype=float)
    radius = np.asarray(radius_earth, dtype=float)
    temperature = np.asarray(temperature_k, dtype=float)
    mu = np.asarray(mean_molecular_weight, dtype=float)
    if any(
        np.any(~np.isfinite(value)) or np.any(value <= 0)
        for value in (mass, radius, temperature, mu)
    ):
        raise ValueError(
            "Mass, radius, temperature, and molecular weight must be positive."
        )
    gravity = (
        GRAVITATIONAL_CONSTANT * mass * EARTH_MASS_KG / (radius * EARTH_RADIUS_M) ** 2
    )
    return BOLTZMANN_CONSTANT * temperature / (mu * ATOMIC_MASS_UNIT_KG * gravity)


def generate_analytic_spectra(
    interior: pd.DataFrame,
    atmosphere: pd.DataFrame,
    wavelengths_um: np.ndarray,
    noise_model: NoiseModel | None = None,
    stellar_radius_solar: float = 0.45,
    seed: int = 44,
) -> SpectrumBatch:
    """Generate a batch of broad-band, scale-height-aware transit spectra.

    Args:
        interior: Interior model frame with true mass, radius, and temperature.
        atmosphere: Closed-composition atmosphere frame from
            :func:`sample_atmosphere_params`.
        wavelengths_um: Shared wavelength grid in microns.
        noise_model: Independent-bin uncertainty prescription.
        stellar_radius_solar: Fixed stellar radius for this proof of concept.
        seed: Measurement-noise seed.

    Returns:
        Noiseless spectra, noisy observations, and broadcast uncertainties.

    Raises:
        ValueError: If rows are misaligned or physical inputs are invalid.
    """

    if len(interior) != len(atmosphere):
        raise ValueError(
            "Interior and atmosphere rows differ: "
            f"{len(interior)} != {len(atmosphere)}."
        )
    if not np.isfinite(stellar_radius_solar) or stellar_radius_solar <= 0:
        raise ValueError("stellar_radius_solar must be finite and positive.")
    wavelengths = np.asarray(wavelengths_um, dtype=float)
    if (
        wavelengths.ndim != 1
        or np.any(~np.isfinite(wavelengths))
        or np.any(wavelengths <= 0)
    ):
        raise ValueError(
            "wavelengths_um must be a one-dimensional finite positive grid."
        )
    required_interior = {"M_p_true", "R_p_true", "T_eq", "simulation_id"}
    required_atmosphere = {
        "simulation_id",
        "X_H2O",
        "X_CO2",
        "X_CH4",
        "X_H2",
        "mu_g_mol",
        "log_P_cloud",
    }
    missing_interior = sorted(required_interior.difference(interior.columns))
    missing_atmosphere = sorted(required_atmosphere.difference(atmosphere.columns))
    if missing_interior or missing_atmosphere:
        raise ValueError(
            f"Missing simulator columns: interior={missing_interior}, "
            f"atmosphere={missing_atmosphere}."
        )
    if not np.array_equal(interior["simulation_id"], atmosphere["simulation_id"]):
        raise ValueError("Interior and atmosphere simulation_id ordering must match.")
    for frame, columns, label in (
        (interior, required_interior - {"simulation_id"}, "interior"),
        (atmosphere, required_atmosphere - {"simulation_id"}, "atmosphere"),
    ):
        values = frame.loc[:, sorted(columns)].to_numpy(dtype=float)
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{label} simulator inputs must all be finite.")

    templates = molecular_templates(wavelengths)
    scale_height = compute_scale_height_m(
        interior["M_p_true"].to_numpy(),
        interior["R_p_true"].to_numpy(),
        interior["T_eq"].to_numpy(),
        atmosphere["mu_g_mol"].to_numpy(),
    )
    mu = atmosphere["mu_g_mol"].to_numpy()
    mass_fraction_h2o = atmosphere["X_H2O"].to_numpy() * 18.01528 / mu
    mass_fraction_co2 = atmosphere["X_CO2"].to_numpy() * 44.0095 / mu
    mass_fraction_ch4 = atmosphere["X_CH4"].to_numpy() * 16.0425 / mu
    # These are fixed, unit-bearing opacity *templates* in m^2/kg. They are not
    # molecular line data. Passing them through the isothermal chord solution
    # preserves logarithmic saturation and the correct scale-height dependence.
    opacity_m2_kg = (
        1.0e-6
        + 10.0 * mass_fraction_h2o[:, None] * templates["H2O"]
        + 20.0 * mass_fraction_co2[:, None] * templates["CO2"]
        + 12.0 * mass_fraction_ch4[:, None] * templates["CH4"]
        + 2.0e-5
        * atmosphere["X_H2"].to_numpy()[:, None]
        * np.power(wavelengths[None, :] / wavelengths.min(), -4.0)
    )
    reference_radius_m = interior["R_p_true"].to_numpy() * EARTH_RADIUS_M
    gravity = (
        GRAVITATIONAL_CONSTANT
        * interior["M_p_true"].to_numpy()
        * EARTH_MASS_KG
        / np.square(reference_radius_m)
    )
    reference_pressure_pa = 10.0 * 1.0e5
    slant_factor = np.sqrt(2.0 * np.pi * reference_radius_m / scale_height)
    tau_zero = (
        opacity_m2_kg
        * (reference_pressure_pa / gravity)[:, None]
        * slant_factor[:, None]
    )
    # Lecavelier/Heng--Kitzmann isothermal chord solution. exp1 ensures the
    # optically thin limit remains finite; clipping is only numerical hygiene.
    tau_safe = np.clip(tau_zero, 1e-12, None)
    euler_mascheroni = 0.5772156649015329
    gas_altitude_scale_heights = np.clip(
        euler_mascheroni + np.log(tau_safe) + exp1(tau_safe), 0.0, 20.0
    )

    cloud_pressure_bar = np.power(10.0, atmosphere["log_P_cloud"].to_numpy())
    cloud_altitude_scale_heights = np.clip(
        np.log(10.0 / cloud_pressure_bar), 0.0, 20.0
    )[:, None]
    effective_scale_heights = np.maximum(
        gas_altitude_scale_heights, cloud_altitude_scale_heights
    )

    transit_radius = (
        reference_radius_m[:, None] + scale_height[:, None] * effective_scale_heights
    )
    star_radius = stellar_radius_solar * SOLAR_RADIUS_M
    noiseless = np.square(transit_radius / star_radius) * 1.0e6

    model = noise_model or NoiseModel()
    one_dimensional_sigma = model.uncertainties(wavelengths)
    uncertainty = np.broadcast_to(one_dimensional_sigma, noiseless.shape).copy()
    observed = noiseless + np.random.default_rng(seed).normal(0.0, uncertainty)
    return SpectrumBatch(wavelengths, noiseless, observed, uncertainty)


def _gated_setup_petitradtrans(wavelength_grid: np.ndarray, species: list[str]):
    """Fail clearly until the post-gate pRT adapter is configured.

    petitRADTRANS 3.x requires explicit pressure grids, mass fractions, fully
    qualified opacity identifiers, and locally installed opacity data. Returning
    a superficially configured object here would make runs irreproducible.

    Args:
        wavelength_grid: Requested grid (unused until the full adapter stage).
        species: Requested species (unused until the full adapter stage).

    Raises:
        NotImplementedError: Always in proof-of-concept version 0.1.
    """

    del wavelength_grid, species
    raise NotImplementedError(
        "petitRADTRANS is intentionally gated behind the validated analytic PoC. "
        "Use generate_analytic_spectra(); configure exact pRT 3.x opacity IDs and "
        "data hashes before enabling the full simulator."
    )
