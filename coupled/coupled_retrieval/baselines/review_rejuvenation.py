"""Exact conditional-prior moves along the analytic model's radius constraint.

At fixed mass, temperature, gas composition, cloud pressure and reference
radius the likelihood is unchanged. In unit-prior coordinates the conditional
density of (solid stick 1, solid stick 2, age) is proportional to 1/(dR/du_hhe).
Independent prior proposals with a Jacobian Metropolis ratio therefore preserve
the full posterior. These moves do not establish convergence of gas or thermal
coordinates; they address the known interior null directions only.
"""

from __future__ import annotations

import numpy as np

from coupled_retrieval.data.review_model import decode


def conditional_interior_moves(unit, steps=64, seed=771):
    samples = np.asarray(unit, dtype=float).copy()
    p = decode(samples)
    radius = p["radius"].copy()
    mass = p["mass"]
    temperature = p["teq"]
    rng = np.random.default_rng(seed)
    alpha = np.array([0.297, 0.275, 0.380])
    pure = (
        np.column_stack((0.977 * mass**0.297, 1.007 * mass**0.275, 1.410 * mass**0.380))
        ** 3
    )
    mass_temperature = (
        2.06 * mass ** (-0.21) * ((temperature / 278.5) ** 4) ** 0.044 / 0.05**0.59
    )
    logrange = np.log(2000.0)
    fmin = 10 ** (-4 + np.log10(2000) * 1e-7)
    fmax = 10 ** (-4 + np.log10(2000) * (1 - 1e-7))

    def setup(stick1, stick2, age):
        iron = 1 - np.sqrt(1 - stick1)
        rock = (1 - iron) * stick2
        volume = np.column_stack((iron, rock, 1 - iron - rock)) * pure
        envelope = mass_temperature * (age / 5) ** (-0.18)
        return volume, envelope

    def calculate(fraction, volume, envelope):
        weights = volume * (1 - fraction[:, None]) ** (3 * alpha)
        total = weights.sum(1)
        core = total ** (1 / 3)
        gas = envelope * fraction**0.59
        derivative = logrange * (
            0.59 * gas
            - core * (weights * alpha).sum(1) / total * fraction / (1 - fraction)
        )
        return core + gas, derivative

    initial_volume, initial_envelope = setup(samples[:, 1], samples[:, 2], p["age"])
    _, current_jacobian = calculate(
        p["interior"][:, 3], initial_volume, initial_envelope
    )
    accepted = 0
    proposals = 0
    for _ in range(steps):
        proposal = rng.uniform(1e-7, 1 - 1e-7, (len(samples), 3))
        volume, envelope = setup(proposal[:, 0], proposal[:, 1], 1 + 9 * proposal[:, 2])
        left = np.full(len(samples), fmin)
        right = np.full(len(samples), fmax)
        low, _ = calculate(left, volume, envelope)
        high, _ = calculate(right, volume, envelope)
        feasible = (radius >= low) & (radius <= high)
        for _iteration in range(44):
            mid = (left + right) / 2
            value, _ = calculate(mid, volume, envelope)
            left = np.where(value < radius, mid, left)
            right = np.where(value >= radius, mid, right)
        fraction = (left + right) / 2
        _, jacobian = calculate(fraction, volume, envelope)
        accept = feasible & (
            rng.uniform(size=len(samples)) < np.minimum(1, current_jacobian / jacobian)
        )
        samples[accept, 1] = proposal[accept, 0]
        samples[accept, 2] = proposal[accept, 1]
        samples[accept, 3] = (np.log10(fraction[accept]) + 4) / np.log10(2000)
        samples[accept, 9] = proposal[accept, 2]
        current_jacobian = np.where(accept, jacobian, current_jacobian)
        accepted += int(accept.sum())
        proposals += len(samples)
    error = float(abs(decode(samples)["radius"] - radius).max())
    if error > 1e-9:
        raise FloatingPointError("Conditional move did not preserve reference radius")
    return samples, dict(
        steps=steps,
        acceptance_fraction=accepted / proposals,
        maximum_radius_change_earth=error,
        invariant_likelihood_coordinates=[
            "mass",
            "reference_radius",
            "temperature",
            "gas_vmr",
            "cloud",
        ],
        changed_unit_columns=[1, 2, 3, 9],
        caveat=(
            "Exact posterior-invariant kernel; convergence of "
            "other coordinates remains to be checked"
        ),
    )
