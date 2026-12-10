"""Numerical checks for the post-grid native reference follow-up."""

import os
import subprocess
import sys
from pathlib import Path


def test_continuous_grid_proposal_density_and_importance_moments():
    program = r"""
import sys,numpy as np
sys.path.insert(0,"scripts")
from native_importance_reference import grid_density,weighted_summary
axes=[np.array([0,.1,.5,1]),np.array([0,.7,1]),np.array([0,.2,1])]
x,y,z=np.meshgrid(*axes,indexing="ij")
pdf=grid_density(axes,np.log((1+x)*(1+2*y)*(1+3*z)))
rng=np.random.default_rng(91)
u=rng.uniform(size=(1000,3))
np.testing.assert_allclose(pdf(u),(1+u[:,0])*(1+2*u[:,1])*(1+3*u[:,2])/7.5,rtol=1e-12)
np.testing.assert_allclose(grid_density(axes,np.zeros((4,3,3)))(u),1.)
u=rng.uniform(size=(100000,2));w=(1+u[:,0])*(1+2*u[:,1])
s=weighted_summary(u,w)
np.testing.assert_allclose(s["mean_unit"],[5/9,7/12],atol=.005)
np.testing.assert_allclose(np.array(s["quantiles_unit"])[1],[np.sqrt(2.5)-1,(np.sqrt(5)-1)/2],atol=.007)
assert 50000<s["ess"]<=100000
assert s["maximum_normalized_weight"]<.001
print("proposal normalization and weighted moments passed")
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=Path(__file__).resolve().parents[1],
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
    assert "weighted moments passed" in result.stdout
