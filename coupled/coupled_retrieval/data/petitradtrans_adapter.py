"""Post-gate petitRADTRANS 3.x setup with explicit units and data provenance."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def compute_tp_profile(
    equilibrium_temperature_k: float,
    kappa_ir_cm2_g: float,
    gamma: float,
    pressure_grid_bar: np.ndarray,
    gravity_cm_s2: np.ndarray | float,
    intrinsic_temperature_k: float = 100.0,
) -> np.ndarray:
    """Evaluate the global-average Guillot (2010) temperature profile.

    This uses the same equation and units as petitRADTRANS 3: pressure in bar,
    opacity in cm²/g, and gravity in cm/s². It replaces the dimensionally
    inconsistent expression in the original build prompt.

    Args:
        equilibrium_temperature_k: Positive equilibrium temperature in kelvin.
        kappa_ir_cm2_g: Positive infrared mean opacity in cm²/g.
        gamma: Positive visible-to-infrared opacity ratio.
        pressure_grid_bar: Positive increasing pressure grid in bar.
        gravity_cm_s2: Positive scalar or pressure-aligned gravity in cm/s².
        intrinsic_temperature_k: Non-negative intrinsic temperature in kelvin.

    Returns:
        Temperature in kelvin, broadcast to the pressure/gravity shape.

    Raises:
        ValueError: If an input is non-finite, non-physical, or not
            broadcast-compatible.
    """

    pressure = np.asarray(pressure_grid_bar, dtype=np.float64)
    gravity = np.asarray(gravity_cm_s2, dtype=np.float64)
    scalars = np.asarray(
        [
            equilibrium_temperature_k,
            kappa_ir_cm2_g,
            gamma,
            intrinsic_temperature_k,
        ],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(scalars)):
        raise ValueError("Temperature-profile scalar inputs must be finite.")
    if equilibrium_temperature_k <= 0 or kappa_ir_cm2_g <= 0 or gamma <= 0:
        raise ValueError(
            "Equilibrium temperature, kappa_IR, and gamma must be positive."
        )
    if intrinsic_temperature_k < 0:
        raise ValueError("intrinsic_temperature_k must be non-negative.")
    if pressure.ndim != 1 or pressure.size < 2:
        raise ValueError("pressure_grid_bar must be a one-dimensional grid.")
    if np.any(~np.isfinite(pressure)) or np.any(pressure <= 0):
        raise ValueError("pressure_grid_bar must contain finite positive values.")
    if np.any(np.diff(pressure) <= 0):
        raise ValueError("pressure_grid_bar must be strictly increasing.")
    if np.any(~np.isfinite(gravity)) or np.any(gravity <= 0):
        raise ValueError("gravity_cm_s2 must contain finite positive values.")
    try:
        pressure, gravity = np.broadcast_arrays(pressure, gravity)
    except ValueError as error:
        raise ValueError(
            "gravity_cm_s2 must be scalar or broadcast-compatible with pressure."
        ) from error

    # Hydrostatic column mass is P/g. One bar is 1e6 dyn/cm², hence the 1e6
    # conversion in the infrared optical depth.
    optical_depth = kappa_ir_cm2_g * pressure * 1.0e6 / gravity
    irradiation_temperature = equilibrium_temperature_k * np.sqrt(2.0)
    root_three = np.sqrt(3.0)
    irradiation_term = (
        2.0 / 3.0
        + 1.0 / (gamma * root_three)
        + (gamma / root_three - 1.0 / (gamma * root_three))
        * np.exp(-gamma * optical_depth * root_three)
    )
    temperature_fourth = (
        0.75 * intrinsic_temperature_k**4 * (2.0 / 3.0 + optical_depth)
        + 0.75 * irradiation_temperature**4 * 0.25 * irradiation_term
    )
    return np.power(temperature_fourth, 0.25)


def setup_petitradtrans(
    wavelength_grid: np.ndarray,
    species: list[str],
    *,
    path_input_data: str | Path,
    pressure_grid_bar: np.ndarray | None = None,
    gas_continuum_contributors: Sequence[str] = ("H2--H2", "H2--He"),
    rayleigh_species: Sequence[str] = ("H2", "He"),
) -> Any:
    """Initialize petitRADTRANS 3.x from explicit local opacity data.

    Args:
        wavelength_grid: Increasing wavelength centers in microns.
        species: Fully qualified pRT line-opacity identifiers. Ambiguous short
            molecule names are rejected to keep opacity provenance stable.
        path_input_data: Existing local pRT input-data directory.
        pressure_grid_bar: Optional increasing pressure grid in bar; defaults
            to 100 log-spaced layers from 1e-6 to 1e2 bar.
        gas_continuum_contributors: Explicit pRT CIA contributors.
        rayleigh_species: Explicit pRT Rayleigh species.

    Returns:
        Configured ``petitRADTRANS.radtrans.Radtrans`` instance.

    Raises:
        ValueError: If grids or opacity identifiers are invalid.
        FileNotFoundError: If the explicit opacity-data root is absent.
        ImportError: If petitRADTRANS or its MPI runtime cannot be imported.

    Notes:
        Construction proves only that requested opacity files load. Instrument
        bin integration, abundance profiles, clouds, and opacity hashes remain
        mandatory in the full simulator.
    """

    wavelengths = np.asarray(wavelength_grid, dtype=np.float64)
    if (
        wavelengths.ndim != 1
        or wavelengths.size < 2
        or np.any(~np.isfinite(wavelengths))
        or np.any(wavelengths <= 0)
        or np.any(np.diff(wavelengths) <= 0)
    ):
        raise ValueError("wavelength_grid must be finite, positive, and increasing.")
    if not species or any(
        not isinstance(item, str) or not item.strip() for item in species
    ):
        raise ValueError("species must contain non-empty pRT opacity identifiers.")
    ambiguous = {"H2O", "CO2", "CH4", "N2", "H2", "He", "H2He"}
    rejected = sorted(ambiguous.intersection(species))
    if rejected:
        raise ValueError(
            "Use fully qualified pRT 3 line-opacity identifiers, not ambiguous "
            f"aliases: {rejected}."
        )
    opacity_root = Path(path_input_data).expanduser().resolve()
    if not opacity_root.is_dir():
        raise FileNotFoundError(
            f"petitRADTRANS input-data directory does not exist: {opacity_root}. "
            "Download a versioned opacity set separately and record its hashes."
        )
    pressures = (
        np.geomspace(1.0e-6, 1.0e2, 100)
        if pressure_grid_bar is None
        else np.asarray(pressure_grid_bar, dtype=np.float64)
    )
    if (
        pressures.ndim != 1
        or pressures.size < 2
        or np.any(~np.isfinite(pressures))
        or np.any(pressures <= 0)
        or np.any(np.diff(pressures) <= 0)
    ):
        raise ValueError(
            "pressure_grid_bar must be finite, positive, and strictly increasing."
        )
    try:
        from petitRADTRANS.radtrans import Radtrans
    except (ImportError, RuntimeError) as error:
        raise ImportError(
            "petitRADTRANS 3.x and a working MPI runtime are required for the "
            "post-gate radiative-transfer adapter."
        ) from error

    return Radtrans(
        pressures=pressures,
        wavelength_boundaries=np.array([wavelengths[0], wavelengths[-1]]),
        line_species=list(species),
        gas_continuum_contributors=list(gas_continuum_contributors),
        rayleigh_species=list(rayleigh_species),
        path_input_data=str(opacity_root),
    )
