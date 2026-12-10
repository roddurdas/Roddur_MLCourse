"""Explicit generative contract for the October simulator calibration study.

The twelve targets replace the old independent reference radius by age.
The interior surrogate supplies the radius used at 10 bar by both backends.
Mass is a thirteenth, marginalized nuisance coordinate. This is a simulator
study; interpreting the surrogate boundary as a physical 10 bar radius remains
an approximation requiring an EOS/evolution model before science inference.
"""

from __future__ import annotations

import numpy as np
from scipy.special import exp1, softmax

from coupled_retrieval.data.generate_spectra import molecular_templates

TARGET_NAMES = (
    "solid_iron_stick",
    "solid_rock_stick",
    "log_f_hhe",
    "ln_h2o_over_h2he",
    "ln_co2_over_h2he",
    "ln_ch4_over_h2he",
    "ln_n2_over_h2he",
    "temperature_k",
    "age_gyr",
    "log_kappa_ir",
    "log_gamma",
    "log_cloud_bar",
)
PHYSICAL_NAMES = (
    "f_iron",
    "f_rock",
    "f_water",
    "f_hhe",
    "x_h2he",
    "x_h2o",
    "x_co2",
    "x_ch4",
    "x_n2",
    "temperature_k",
    "age_gyr",
    "kappa_ir_cm2_g",
    "gamma_visible_ir",
    "cloud_pressure_bar",
)
RATIO_LOWER = np.array([-13.8, -18.4, -18.4, -13.8])
RATIO_UPPER = np.array([-0.7, -0.7, -0.7, 2.3])
MOLAR_MASSES = np.array([2.01588, 4.002602, 18.01528, 44.0095, 16.0425, 28.0134])


def decode(unit):
    """Decode independent uniform coordinates to physical simulator inputs."""
    u = np.atleast_2d(np.asarray(unit, dtype=float))
    if u.shape[1] != 13 or np.any((u < 0) | (u > 1)):
        raise ValueError("Expected thirteen unit-cube coordinates.")
    mass = 1 + 7 * u[:, 0]
    iron = 1 - np.sqrt(1 - u[:, 1])
    rock = (1 - iron) * u[:, 2]
    solid = np.column_stack((iron, rock, 1 - iron - rock))
    hhe = 10 ** (-4 + np.log10(2000) * u[:, 3])
    interior = np.column_stack((solid * (1 - hhe[:, None]), hhe))
    ratios = RATIO_LOWER + (RATIO_UPPER - RATIO_LOWER) * u[:, 4:8]
    atm = softmax(np.column_stack((np.zeros(len(u)), ratios)), axis=1)
    vmr = np.column_stack((0.85 * atm[:, 0], 0.15 * atm[:, 0], atm[:, 1:]))
    mu = vmr @ MOLAR_MASSES
    teq = 200 + 1000 * u[:, 8]
    age = 1 + 9 * u[:, 9]
    kappa = 10 ** (-4 + 4 * u[:, 10])
    gamma = 0.05 * 400 ** u[:, 11]
    cloud = 10 ** (-6 + 8 * u[:, 12])
    solid_mass = mass * (1 - hhe)
    pure = np.column_stack(
        (
            0.977 * solid_mass**0.297,
            1.007 * solid_mass**0.275,
            1.410 * solid_mass**0.380,
        )
    )
    core = (np.sum(solid * pure**3, axis=1)) ** (1 / 3)
    envelope = (
        2.06
        * mass ** (-0.21)
        * (hhe / 0.05) ** 0.59
        * ((teq / 278.5) ** 4) ** 0.044
        * (age / 5) ** (-0.18)
    )
    radius = core + envelope
    return dict(
        mass=mass,
        interior=interior,
        atmosphere=atm,
        vmr=vmr,
        mu=mu,
        teq=teq,
        age=age,
        kappa=kappa,
        gamma=gamma,
        cloud=cloud,
        radius=radius,
        gravity=6.67430e-8 * mass * 5.9722e27 / (radius * 6.371e8) ** 2,
    )


def accepted_prior(count, seed):
    """IID rejection sample the declared radius-selected prior."""
    rng = np.random.default_rng(seed)
    rows = []
    total = 0
    while total < count:
        unit = rng.uniform(1e-7, 1 - 1e-7, (max(1024, 2 * (count - total)), 13))
        physical = decode(unit)
        ok = (physical["radius"] >= 1) & (physical["radius"] <= 3.5)
        rows.append(unit[ok])
        total += np.sum(ok)
    return np.concatenate(rows)[:count]


def analytic_depth(unit, wavelengths):
    """Vectorized analytic transmission using the same declared 10 bar radius."""
    p = decode(unit)
    wave = np.asarray(wavelengths)
    template = molecular_templates(wave)
    fractions = p["vmr"] * MOLAR_MASSES / p["mu"][:, None]
    opacity = (
        1e-6
        + 10 * fractions[:, 2, None] * template["H2O"]
        + 20 * fractions[:, 3, None] * template["CO2"]
        + 12 * fractions[:, 4, None] * template["CH4"]
        + 2e-5 * p["vmr"][:, 0, None] * (wave[None] / 0.6) ** (-4)
    )
    # Analytic backend is isothermal; kappa and gamma are nuisance targets
    # that only affect the pRT backend. This distinction is recorded.
    gravity = p["gravity"] / 100
    radius = p["radius"] * 6.371e6
    scale = 1.380649e-23 * p["teq"] / (p["mu"] * 1.66053906660e-27 * gravity)
    tau = np.clip(
        opacity
        * (1e6 / gravity)[:, None]
        * np.sqrt(2 * np.pi * radius / scale)[:, None],
        1e-12,
        None,
    )
    gas = np.clip(0.5772156649015329 + np.log(tau) + exp1(tau), 0, 20)
    cloud = np.clip(np.log(10 / p["cloud"]), 0, 20)[:, None]
    transit_radius = radius[:, None] + scale[:, None] * np.maximum(gas, cloud)
    return 1e6 * (transit_radius / (0.45 * 6.957e8)) ** 2


def feasible_radius_support(physical):
    """Whether any allowed mass can realize the selected radius range.

    Radius is convex as a function of log mass for this surrogate. Its maximum
    is at an endpoint, and a derivative bisection finds the possible interior
    minimum. This avoids conditioning on the unknown true mass of a test case.
    Physical column order is PHYSICAL_NAMES.
    """
    values = np.atleast_2d(physical)
    hhe = values[:, 3]
    solid = values[:, :3] / (1 - hhe[:, None])
    teq, age = values[:, 9], values[:, 10]
    envelope_coefficient = (
        2.06
        * (hhe / 0.05) ** 0.59
        * ((teq / 278.5) ** 4) ** 0.044
        * (age / 5) ** (-0.18)
    )
    alpha = np.array([0.297, 0.275, 0.380])

    def evaluate(logmass):
        mass = np.exp(logmass)
        mz = mass * (1 - hhe)
        radii = np.column_stack(
            (0.977 * mz**0.297, 1.007 * mz**0.275, 1.410 * mz**0.380)
        )
        volume = solid * radii**3
        core = volume.sum(1) ** (1 / 3)
        envelope = envelope_coefficient * mass ** (-0.21)
        derivative = core * (volume * alpha).sum(1) / volume.sum(1) - 0.21 * envelope
        return core + envelope, derivative

    left = np.zeros(len(values))
    right = np.full(len(values), np.log(8.0))
    rleft, dleft = evaluate(left)
    rright, dright = evaluate(right)
    for _ in range(24):
        midpoint = (left + right) / 2
        _, derivative = evaluate(midpoint)
        left = np.where(derivative < 0, midpoint, left)
        right = np.where(derivative >= 0, midpoint, right)
    rmid, _ = evaluate((left + right) / 2)
    minimum = np.where((dleft < 0) & (dright > 0), rmid, np.minimum(rleft, rright))
    return (minimum <= 3.5 + 1e-7) & (np.maximum(rleft, rright) >= 1 - 1e-7)


def log_likelihood(unit, observation, wave, response, sigma, mode="joint"):
    """Nuisance-marginal reference integrates all thirteen coordinates.

    Scalar sigmas depend on each candidate truth, exactly as in simulation.
    No observed or archived true absolute sigma is conditioned on.
    """
    p = decode(unit)
    if p["radius"][0] < 1 or p["radius"][0] > 3.5:
        return -np.inf
    mean = np.array([p["mass"][0], p["radius"][0]])
    scales = mean * np.array([0.05, 0.02])
    value = -0.5 * np.sum(
        ((observation[:2] - mean) / scales) ** 2
        + 2 * np.log(scales)
        + np.log(2 * np.pi)
    )
    if mode == "joint":
        depth = analytic_depth(unit, wave)[0] @ response.T
        value -= 0.5 * np.sum(
            ((observation[2:] - depth) / sigma) ** 2
            + 2 * np.log(sigma)
            + np.log(2 * np.pi)
        )
    return float(value)
