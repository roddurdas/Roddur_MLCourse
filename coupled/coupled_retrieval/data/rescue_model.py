"""Controlled pRT contracts and numerical reference sampling for follow-up."""

from itertools import product

import numpy as np
from scipy.integrate import trapezoid

from coupled_retrieval.data.review_model import MOLAR_MASSES

G_CGS = 6.67430e-8
M_EARTH = 5.9722e27
R_EARTH = 6.371e8
R_STAR = 0.45 * 6.957e10


def controlled_physics(unit):
    """2D/3D control; all other quantities are known by design, not inferred."""
    u = np.atleast_2d(np.asarray(unit, dtype=float))
    if u.shape[1] not in (2, 3) or np.any((u < 0) | (u > 1)):
        raise ValueError("Expected two or three bounded unit coordinates")
    water = 10 ** (-6 + 4 * u[:, 0])
    rest = 1 - water - 1e-4 - 1e-5 - 1e-4
    vmr = np.column_stack(
        (
            0.85 * rest,
            0.15 * rest,
            water,
            np.full(len(u), 1e-4),
            np.full(len(u), 1e-5),
            np.full(len(u), 1e-4),
        )
    )
    mu = vmr @ MOLAR_MASSES
    return dict(
        mass=np.full(len(u), 4.0),
        radius=np.full(len(u), 2.0),
        gravity=np.full(len(u), G_CGS * 4 * M_EARTH / (2 * R_EARTH) ** 2),
        teq=400 + 500 * u[:, 1],
        cloud=10 ** (-4 + 4 * u[:, 2])
        if u.shape[1] == 3
        else np.full(len(u), 10**-0.5),
        kappa=np.full(len(u), 0.01),
        gamma=np.full(len(u), 0.4),
        vmr=vmr,
        mu=mu,
    )


def passband_radius(depth_ppm, edges):
    """Radius for flat effective spectral weighting per unit wavelength."""
    depths = np.asarray(depth_ppm)
    widths = np.diff(edges)
    if depths.shape[-1] != len(widths) or np.any(depths <= 0):
        raise ValueError("Positive depths and matching finite bins required")
    return (
        R_STAR / R_EARTH * np.sqrt(np.average(depths, axis=-1, weights=widths) * 1e-6)
    )


def hydrostatic_reanchor(
    radius_cm, mass_earth, pressure, temperature, mu, new_pressure
):
    """Ideal-gas spherical hydrostatic re-anchoring, holding the T(P) profile."""
    p = np.asarray(pressure, dtype=float)
    t = np.asarray(temperature, dtype=float)
    if new_pressure < p.min() or new_pressure > p.max():
        raise ValueError("No pressure extrapolation")
    lo, hi = sorted((10.0, float(new_pressure)))
    nodes = np.unique(np.r_[lo, p[(p > lo) & (p < hi)], hi])
    integral = trapezoid(np.interp(np.log(nodes), np.log(p), t) / mu, np.log(nodes))
    if new_pressure < 10:
        integral = -integral
    inverse = (
        1 / radius_cm
        + 1.380649e-16 / (G_CGS * mass_earth * M_EARTH * 1.66053906660e-24) * integral
    )
    if inverse <= 0:
        raise ValueError("Hydrostatic profile has no finite positive radius")
    return 1 / inverse


def sample_grid_density(axes, log_density, draws, seed):
    """Exactly sample the piecewise multilinear density defined at grid nodes.

    This is exact for the interpolated density, not for a finite-grid physical
    posterior. Cell volume and boundary widths are included. Corner mixtures
    reduce each within-cell coordinate to a Beta(1,2) or Beta(2,1) draw.
    """
    axes = [np.asarray(a) for a in axes]
    shape = tuple(len(a) for a in axes)
    logp = np.asarray(log_density)
    if logp.shape != shape or any(np.any(np.diff(a) <= 0) for a in axes):
        raise ValueError("Increasing axes and matching density shape required")
    if not np.isfinite(logp).any():
        raise ValueError("Empty finite grid density")
    density = np.exp(logp - np.nanmax(logp))
    density = np.where(np.isfinite(density), density, 0)
    bits = np.array(list(product((0, 1), repeat=len(axes))))
    cells = tuple(s - 1 for s in shape)
    corner = np.stack(
        [
            density[
                tuple(slice(b, b + n) for b, n in zip(bit, cells, strict=True))
            ].ravel()
            for bit in bits
        ]
    )
    volume = np.ones(cells)
    for j, a in enumerate(axes):
        size = [1] * len(axes)
        size[j] = len(a) - 1
        volume *= np.diff(a).reshape(size)
    weights = corner.mean(0) * volume.ravel()
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(weights), draws, p=weights / weights.sum())
    c = corner[:, selected]
    c = np.cumsum(c / c.sum(0), axis=0)
    selected_corner = np.minimum((rng.random(draws)[None] > c).sum(0), len(bits) - 1)
    indices = np.array(np.unravel_index(selected, cells)).T
    uniform = np.sqrt(rng.random((draws, len(axes))))
    fraction = np.where(bits[selected_corner] == 1, uniform, 1 - uniform)
    result = np.empty_like(fraction)
    for j, a in enumerate(axes):
        result[:, j] = a[indices[:, j]] + fraction[:, j] * np.diff(a)[indices[:, j]]
    return result
