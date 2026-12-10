import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from coupled_retrieval.data.real_case import (
    envelope_for_radius, gas_composition, interior_radius, profile_offsets,
    split_residual,
)
from coupled_retrieval.data.review_model import decode


def test_composition_closes_and_ratios_are_not_absolute_vmrs():
    vmr, mass, mu = gas_composition([-4, -3, -2])
    assert vmr.sum() == pytest.approx(1)
    assert mass.sum() == pytest.approx(1)
    assert vmr[4] / (vmr[0] + vmr[1]) == pytest.approx(.01)
    assert 2 < mu < 3


def test_asymmetric_residual_uses_declared_side():
    np.testing.assert_allclose(split_residual([8, 14], [10, 10], [2, 2], [4, 4]), [-1, 1])
    with pytest.raises(ValueError):
        split_residual([1], [1], [0], [1])


def test_offset_profile_matches_direct_optimization():
    prediction, observed = np.array([100., 100., 100.]), np.array([111., 122., 103.])
    minus, plus = np.array([2., 3., 4.]), np.array([3., 5., 6.])
    adjusted, offsets = profile_offsets(prediction, observed, minus, plus,
                                       ['NRS1'] * 3, [True] * 3)
    def objective(offset):
        return np.sum(split_residual(prediction + offset, observed, minus, plus)**2) + (offset / 50)**2
    fitted = minimize_scalar(objective, bounds=(-300, 300), method='bounded')
    assert offsets[0] == pytest.approx(fitted.x, abs=1e-4)
    np.testing.assert_allclose(adjusted, prediction + offsets[0])
    assert offsets[1] == 0


def test_surrogate_formula_matches_original_and_inverts_radius():
    p = decode(np.full((1, 13), .4))
    hhe = p['interior'][0, 3]
    solid = p['interior'][0, :3] / (1 - hhe)
    arguments = (p['mass'][0], solid, hhe, p['teq'][0], p['age'][0])
    radius = interior_radius(*arguments)
    assert radius == pytest.approx(p['radius'][0], abs=1e-12)
    solved = envelope_for_radius(radius, p['mass'][0], solid, p['teq'][0], p['age'][0])
    assert solved == pytest.approx(hhe, rel=1e-9)
    assert envelope_for_radius(.1, 8.63, solid, 350, 5) is None
