"""Small, explicit contracts for a real-data forward-model compatibility study.

These functions do not turn optimization results into posterior samples.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from coupled_retrieval.data.review_model import MOLAR_MASSES


def gas_composition(log_ratios):
    """H2O, CO2, CH4 ratios relative to H2+He; trace N2 ratio fixed at 1e-4."""
    ratios = 10.0 ** np.asarray(log_ratios, dtype=float)
    if ratios.shape != (3,) or not np.isfinite(ratios).all():
        raise ValueError("Three finite log10 ratios required")
    fractions = np.r_[1.0, ratios, 1e-4]
    fractions /= fractions.sum()
    vmr = np.r_[0.85 * fractions[0], 0.15 * fractions[0], fractions[1:]]
    mu = float(vmr @ MOLAR_MASSES)
    return vmr, vmr * MOLAR_MASSES / mu, mu


def split_residual(prediction, observed, error_minus, error_plus):
    """Two-piece quadratic likelihood approximation to quoted asymmetric errors.

    The mode is the reported depth. Below/above that mode use the quoted
    lower/upper scale. Its two-piece-normal normalization is parameter constant.
    This is an explicit likelihood approximation, not a reconstructed light curve.
    """
    delta = np.asarray(prediction) - np.asarray(observed)
    minus, plus = np.asarray(error_minus), np.asarray(error_plus)
    if np.any(minus <= 0) or np.any(plus <= 0):
        raise ValueError("Strictly positive uncertainties required")
    return delta / np.where(delta < 0, minus, plus)


def profile_offsets(prediction, observed, minus, plus, instrument, active,
                    scale=50.0, enabled=True):
    """Profile NRS1/NRS2 additive offsets with N(0,scale^2) penalties.

    NIRISS orders define the reference level. Offsets are bounded at +/-300 ppm.
    This is profiling, not marginalization, and is labelled as such in reports.
    """
    instrument, active = np.asarray(instrument), np.asarray(active, dtype=bool)
    adjusted = np.asarray(prediction, dtype=float).copy()
    offsets = []
    for label in ("NRS1", "NRS2"):
        selected = (instrument == label) & active
        value = 0.0
        if enabled and selected.any():
            def score(offset):
                delta = adjusted[selected] + offset - observed[selected]
                sigma = np.where(delta < 0, minus[selected], plus[selected])
                return float(np.sum(delta / sigma**2) + offset / scale**2)
            if score(-300) >= 0:
                value = -300.0
            elif score(300) <= 0:
                value = 300.0
            else:
                value = float(brentq(score, -300, 300, xtol=1e-9))
        adjusted[instrument == label] += value
        offsets.append(value)
    return adjusted, np.asarray(offsets)


def interior_radius(mass, solid, hhe, teq, age):
    """The existing surrogate formula, also evaluable outside its training prior.

    Extending its numerical domain is NOT independent physical validation.
    Solid composition is normalized within the non-envelope mass.
    """
    solid = np.asarray(solid, dtype=float)
    if solid.shape != (3,) or np.any(solid < 0) or not np.isclose(solid.sum(), 1):
        raise ValueError("Normalized nonnegative iron/rock/water fractions required")
    mz = mass * (1 - hhe)
    pure = np.array([0.977 * mz**0.297, 1.007 * mz**0.275, 1.410 * mz**0.380])
    core = float(np.sum(solid * pure**3) ** (1 / 3))
    envelope = (2.06 * mass**(-0.21) * (hhe / .05)**.59
                * ((teq / 278.5)**4)**.044 * (age / 5)**(-.18))
    return core + envelope


def envelope_for_radius(radius, mass, solid, teq, age):
    """Solve the surrogate radius constraint without inferring a composition."""
    def residual(log_fraction):
        return interior_radius(mass, solid, 10**log_fraction, teq, age) - radius
    low, high = -4.0, np.log10(.2)
    if residual(low) * residual(high) > 0:
        return None
    return float(10**brentq(residual, low, high, xtol=1e-12))
