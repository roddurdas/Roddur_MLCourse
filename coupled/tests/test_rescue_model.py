import numpy as np
import pytest

from coupled_retrieval.data.rescue_model import (
    R_EARTH,
    R_STAR,
    controlled_physics,
    hydrostatic_reanchor,
    passband_radius,
    sample_grid_density,
)
from coupled_retrieval.data.review_model import MOLAR_MASSES


@pytest.mark.parametrize("dimension", [2, 3])
def test_control_gas_closure_and_physical_ranges(dimension):
    p = controlled_physics(np.random.default_rng(9).uniform(size=(100, dimension)))
    np.testing.assert_allclose(p["vmr"].sum(1), 1)
    mass = p["vmr"] * MOLAR_MASSES / p["mu"][:, None]
    np.testing.assert_allclose(mass.sum(1), 1)
    assert np.all((p["teq"] >= 400) & (p["teq"] <= 900))
    assert np.all(p["vmr"] > 0)


def test_multilinear_grid_sampler_includes_volumes_and_boundary_cells():
    axes = [np.array([0.0, 0.1, 0.5, 1.0]), np.array([0.0, 0.7, 1.0])]
    samples = sample_grid_density(axes, np.zeros((4, 3)), 80000, 42)
    np.testing.assert_allclose(samples.mean(0), 0.5, atol=0.004)
    np.testing.assert_allclose(samples.var(0), 1 / 12, atol=0.002)


def test_multilinear_sampler_matches_exact_linear_density_moments():
    axes = [np.linspace(0, 1, 8), np.linspace(0, 1, 5)]
    density = (1 + axes[0][:, None]) * (1 + 2 * axes[1][None, :])
    samples = sample_grid_density(axes, np.log(density), 80000, 177)
    np.testing.assert_allclose(samples.mean(0), [5 / 9, 7 / 12], atol=0.004)
    with pytest.raises(ValueError):
        sample_grid_density(axes, np.zeros((1, 1)), 10, 42)


def test_passband_radius_averages_depth_not_radius():
    radius = passband_radius(np.array([[1000.0, 4000.0]]), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(radius, R_STAR / R_EARTH * np.sqrt(0.0025))


def test_spherical_hydrostatic_reanchor_has_correct_sign_and_mu_dependence():
    p = np.geomspace(1e-6, 100, 100)
    t = np.full(100, 600.0)
    radius = 2 * R_EARTH
    thin = hydrostatic_reanchor(radius, 4.0, p, t, 2.3, 1.0)
    heavy = hydrostatic_reanchor(radius, 4.0, p, t, 10.0, 1.0)
    assert thin > heavy > radius
    assert hydrostatic_reanchor(radius, 4.0, p, t, 2.3, 10.0) == pytest.approx(radius)
    with pytest.raises(ValueError):
        hydrostatic_reanchor(radius, 4.0, p, t, 2.3, 1e-9)


def test_followup_encoders_and_coupling_heads_execute_in_isolated_process():
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    program = """
import sys, torch, numpy as np
sys.path.insert(0, 'scripts')
import rescue_training as r
torch.set_num_threads(1)
for d in (2,12):
 for encoder,size in [('cnn',404),('flat',104),('shape',105)]:
  m=r.Posterior(d,encoder)
  x=torch.randn(4,size)
  dist=m.distribution(x)
  loss=-dist.log_prob(torch.randn(4,d)).mean()
  loss.backward()
  assert torch.isfinite(loss)
  assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
  assert dist.sample((8,)).shape==(8,4,d)
sc=np.ones((20,4));dep=np.random.default_rng(4).normal(2000,100,(20,100))
u=np.random.default_rng(5).uniform(.01,.99,(20,2))
s=r.fit_statistics(sc[:10],dep[:10],u[:10])
for encoder in ('cnn','flat','shape'):
 for mode in ('joint','bulk'):
  x,y=r.transform(sc,dep,u,s,encoder,mode)
  assert torch.isfinite(x).all() and torch.isfinite(y).all()
print('Six encoder/head gradients, joint draws, and preprocessing combinations passed')
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=repo,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "passed" in result.stdout
