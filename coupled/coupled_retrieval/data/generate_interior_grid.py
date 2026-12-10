"""Fast, explicitly approximate interior forward model.

This module is intended for the proof-of-concept gate, not for physical claims.
The solid-layer relation mixes the volumes of pure-composition power-law
surrogates. It does not solve hydrostatic structure or a layer-specific equation
of state. The H/He thickness uses equation 4 of Lopez & Fortney (2014), within
that fit's stated grid (1--20 Earth masses and 0.01--20% envelope mass):
https://doi.org/10.1088/0004-637X/792/1/1.

Replacing this module with an EOS/evolution-grid interpolator is a required
model-discrepancy study before any astrophysical interpretation.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import qmc

COMPOSITION_COLUMNS = ("f_iron", "f_rock", "f_water", "f_HHe")
_EPS = np.finfo(float).eps


def _bounds(config: Mapping[str, float] | None) -> dict[str, float]:
    """Return simulator bounds with documented proof-of-concept defaults."""

    defaults = {
        "mass_min_earth": 1.0,
        "mass_max_earth": 8.0,
        "equilibrium_temperature_min_k": 200.0,
        "equilibrium_temperature_max_k": 1200.0,
        "age_min_gyr": 1.0,
        "age_max_gyr": 10.0,
        "mass_fraction_hhe_min": 1e-4,
        "mass_fraction_hhe_max": 0.20,
    }
    if config is not None:
        defaults.update(
            {key: float(value) for key, value in config.items() if key in defaults}
        )
    return defaults


def sample_interior_params(
    n_samples: int,
    seed: int = 42,
    config: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Sample masses and simplex-valued layer fractions using scrambled LHS.

    Solid composition follows a uniform Dirichlet distribution, constructed by
    normalizing exponential variates. H/He mass fraction is sampled log-uniformly
    over the validity range of the adopted envelope fit. Consequently, the four
    reported fractions close to one by construction rather than by rejection.

    Args:
        n_samples: Number of stratified quasi-random design points to draw.
        seed: Scrambling seed for Latin hypercube sampling.
        config: Optional bounds matching keys in ``config/poc_config.yaml``.

    Returns:
        DataFrame containing true mass, four mass fractions, equilibrium
        temperature, incident flux relative to Earth, and age.

    Raises:
        ValueError: If the sample count or configured limits are invalid.

    Example:
        >>> frame = sample_interior_params(32, seed=7)
        >>> np.allclose(frame[list(COMPOSITION_COLUMNS)].sum(axis=1), 1.0)
        True
    """

    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    limits = _bounds(config)
    for lower, upper in (
        ("mass_min_earth", "mass_max_earth"),
        ("equilibrium_temperature_min_k", "equilibrium_temperature_max_k"),
        ("age_min_gyr", "age_max_gyr"),
        ("mass_fraction_hhe_min", "mass_fraction_hhe_max"),
    ):
        if limits[lower] >= limits[upper]:
            raise ValueError(
                f"Expected {lower} < {upper}, got {limits[lower]} >= {limits[upper]}."
            )
        if not np.isfinite(limits[lower]) or not np.isfinite(limits[upper]):
            raise ValueError(f"Configured bounds {lower}/{upper} must be finite.")
    if limits["mass_min_earth"] < 1.0 or limits["mass_max_earth"] > 20.0:
        raise ValueError(
            "Mass bounds must stay within the 1--20 Earth-mass fit domain."
        )
    if limits["equilibrium_temperature_min_k"] <= 0 or limits["age_min_gyr"] < 0.1:
        raise ValueError("Temperature and age bounds must be strictly positive.")
    if limits["age_max_gyr"] > 10.0:
        raise ValueError("Age bounds must stay within the 0.1--10 Gyr source grid.")
    flux_bounds = np.power(
        np.array(
            [
                limits["equilibrium_temperature_min_k"],
                limits["equilibrium_temperature_max_k"],
            ]
        )
        / 278.5,
        4,
    )
    if flux_bounds[0] < 0.1 or flux_bounds[1] > 1000.0:
        raise ValueError(
            "Temperature bounds imply flux outside the 0.1--1000 F_earth source grid."
        )
    if limits["mass_fraction_hhe_min"] < 1e-4 or limits["mass_fraction_hhe_max"] > 0.20:
        raise ValueError("H/He bounds must stay within the 0.0001--0.20 fit domain.")

    # Dimensions: mass, H/He, three exponential draws for the solid simplex,
    # equilibrium temperature, and age.
    unit = qmc.LatinHypercube(d=7, seed=seed).random(n_samples)
    mass = limits["mass_min_earth"] + unit[:, 0] * (
        limits["mass_max_earth"] - limits["mass_min_earth"]
    )
    log_hhe_min = np.log10(limits["mass_fraction_hhe_min"])
    log_hhe_max = np.log10(limits["mass_fraction_hhe_max"])
    f_hhe = np.power(10.0, log_hhe_min + unit[:, 1] * (log_hhe_max - log_hhe_min))

    exponential = -np.log(np.clip(unit[:, 2:5], _EPS, 1.0))
    solid_relative = exponential / exponential.sum(axis=1, keepdims=True)
    solid_absolute = solid_relative * (1.0 - f_hhe[:, None])

    temperature = limits["equilibrium_temperature_min_k"] + unit[:, 5] * (
        limits["equilibrium_temperature_max_k"]
        - limits["equilibrium_temperature_min_k"]
    )
    age = limits["age_min_gyr"] + unit[:, 6] * (
        limits["age_max_gyr"] - limits["age_min_gyr"]
    )
    # With the same redistribution assumptions used by Lopez & Fortney, an
    # Earth-equivalent equilibrium temperature is about 278.5 K and F ∝ T_eq^4.
    incident_flux = np.power(temperature / 278.5, 4)

    return pd.DataFrame(
        {
            "simulation_id": np.arange(n_samples, dtype=np.int64),
            "M_p_true": mass,
            "f_iron": solid_absolute[:, 0],
            "f_rock": solid_absolute[:, 1],
            "f_water": solid_absolute[:, 2],
            "f_HHe": f_hhe,
            "T_eq": temperature,
            "incident_flux_earth": incident_flux,
            "age_gyr": age,
        }
    )


def pure_component_radius(mass_earth: np.ndarray | float, component: str) -> np.ndarray:
    """Evaluate a pure-composition mass--radius power-law surrogate.

    Args:
        mass_earth: Positive planet mass in Earth masses.
        component: One of ``iron``, ``rock``, or ``water``.

    Returns:
        Radius in Earth radii.

    Raises:
        ValueError: If masses are non-positive or the component is unknown.
    """

    coefficients = {
        "iron": (0.977, 0.297),
        "rock": (1.007, 0.275),
        "water": (1.410, 0.380),
    }
    if component not in coefficients:
        raise ValueError(
            f"Unknown component {component!r}; expected one of {sorted(coefficients)}."
        )
    mass = np.asarray(mass_earth, dtype=float)
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
        raise ValueError(f"mass_earth must be finite and positive; got {mass_earth!r}.")
    coefficient, exponent = coefficients[component]
    return coefficient * np.power(mass, exponent)


def compute_mass_radius(params: pd.DataFrame) -> pd.DataFrame:
    """Compute solid radius plus Lopez--Fortney H/He envelope thickness.

    The solid radius is the cube root of the mass-fraction-weighted pure-model
    volumes at the solid-core mass. This additive-volume rule is only a smooth,
    inexpensive surrogate; real differentiated layers are compressed by the
    overlying material. The envelope term is an atmospheric *thickness* and is
    added to the solid radius, as in Lopez & Fortney (2014), rather than treated
    as another solid volume.

    Args:
        params: Frame returned by :func:`sample_interior_params`.

    Returns:
        Copy of ``params`` with ``R_core_true``, ``R_env_true``, and ``R_p_true``.

    Raises:
        ValueError: If fractions do not close, values are out of bounds, or the
            envelope fit is evaluated beyond its published domain.
    """

    required = {"M_p_true", "incident_flux_earth", "age_gyr", *COMPOSITION_COLUMNS}
    missing = sorted(required.difference(params.columns))
    if missing:
        raise ValueError(f"Interior frame is missing required columns: {missing}.")

    fractions = params.loc[:, COMPOSITION_COLUMNS].to_numpy(dtype=float)
    if np.any(~np.isfinite(fractions)) or np.any(fractions < 0):
        raise ValueError("Layer mass fractions must be finite and non-negative.")
    closure = fractions.sum(axis=1)
    if not np.allclose(closure, 1.0, atol=1e-10, rtol=0.0):
        index = int(np.argmax(np.abs(closure - 1.0)))
        raise ValueError(
            "Layer mass fractions must sum to one; "
            f"row {index} sums to {closure[index]:.16g}."
        )

    mass = params["M_p_true"].to_numpy(dtype=float)
    f_hhe = params["f_HHe"].to_numpy(dtype=float)
    if np.any(~np.isfinite(mass)) or np.any((mass < 1.0) | (mass > 20.0)):
        raise ValueError("Lopez--Fortney envelope fit requires 1 <= M/M_earth <= 20.")
    if np.any((f_hhe < 1e-4) | (f_hhe > 0.20)):
        raise ValueError(
            "Lopez--Fortney envelope fit requires 0.0001 <= f_HHe <= 0.20."
        )

    solid_total = 1.0 - f_hhe
    solid_relative = fractions[:, :3] / solid_total[:, None]
    solid_mass = mass * solid_total
    pure_radii = np.column_stack(
        [
            pure_component_radius(solid_mass, "iron"),
            pure_component_radius(solid_mass, "rock"),
            pure_component_radius(solid_mass, "water"),
        ]
    )
    core_radius = np.cbrt(np.sum(solid_relative * pure_radii**3, axis=1))

    flux = params["incident_flux_earth"].to_numpy(dtype=float)
    age = params["age_gyr"].to_numpy(dtype=float)
    if (
        np.any(~np.isfinite(flux))
        or np.any(~np.isfinite(age))
        or np.any(flux <= 0)
        or np.any(age <= 0)
    ):
        raise ValueError("Incident flux and age must be finite and positive.")
    if np.any((flux < 0.1) | (flux > 1000.0)) or np.any((age < 0.1) | (age > 10.0)):
        raise ValueError(
            "Lopez--Fortney source grid requires 0.1 <= flux/F_earth <= 1000 "
            "and 0.1 <= age/Gyr <= 10."
        )
    envelope_radius = (
        2.06
        * np.power(mass, -0.21)
        * np.power(f_hhe / 0.05, 0.59)
        * np.power(flux, 0.044)
        * np.power(age / 5.0, -0.18)
    )

    output = params.copy()
    output["R_core_true"] = core_radius
    output["R_env_true"] = envelope_radius
    output["R_p_true"] = core_radius + envelope_radius
    return output


def add_observational_noise(
    data: pd.DataFrame,
    snr_M: float = 20.0,
    snr_R: float = 50.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw heteroscedastic Gaussian mass and radius observations.

    Args:
        data: Frame containing ``M_p_true`` and ``R_p_true``.
        snr_M: Mass signal-to-noise ratio.
        snr_R: Radius signal-to-noise ratio.
        seed: Noise-generator seed.

    Returns:
        Copy with observed ``M_p``, ``R_p`` and their one-sigma errors.

    Raises:
        ValueError: If required columns or positive signal-to-noise values are
            missing.
    """

    if snr_M <= 0 or snr_R <= 0:
        raise ValueError(f"SNR values must be positive, got {snr_M=} and {snr_R=}.")
    missing = sorted({"M_p_true", "R_p_true"}.difference(data.columns))
    if missing:
        raise ValueError(f"Interior frame is missing required columns: {missing}.")
    output = data.copy()
    sigma_mass = output["M_p_true"].to_numpy(dtype=float) / snr_M
    sigma_radius = output["R_p_true"].to_numpy(dtype=float) / snr_R
    generator = np.random.default_rng(seed)
    output["sigma_M"] = sigma_mass
    output["sigma_R"] = sigma_radius
    output["M_p"] = generator.normal(output["M_p_true"], sigma_mass)
    output["R_p"] = generator.normal(output["R_p_true"], sigma_radius)
    return output
