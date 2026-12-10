"""The declared physical restriction must not depend on noisy observations."""

import os
import subprocess
import sys
from pathlib import Path


def test_compact_prior_mask_and_matched_train_final_partitioning(tmp_path):
    program = r"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,"scripts")
from prepare_compact_domain import compact_mask
import rescue_training as r
depth=np.full((6,100),2000.)
depth[4,0]=1e6;depth[5,0]=np.nan
bad=np.array([False,True,False,False,False,False])
cold=np.array([False,False,True,False,False,False])
extent=np.array([3.,3.,3.,4.01,3.,3.])
np.testing.assert_array_equal(compact_mask(depth,bad,cold,extent,np.full(6,2.)),[True,False,False,False,False,False])
root=Path(sys.argv[1]);old=root/"old";new=root/"new"
for d in (old/"data",new/"data"):d.mkdir(parents=True)
unit=np.full((5,13),.5);sc=np.ones((5,4));spectrum=np.full((5,100),2000.)
np.savez(old/"data/design.npz",unit=unit,scalars=sc,split=[0,0,0,1,2],spectral_noise=np.zeros_like(spectrum))
np.savez(old/"data/prt_spectra.npz",noiseless=spectrum)
np.savez(new/"data/compact_original.npz",accepted=[True,False,True,True,False])
np.savez(new/"data/full_fresh.npz",unit=unit,scalars=sc,split=[2,2,3,3,3],observed=spectrum,depth=spectrum)
np.savez(new/"data/compact_fresh.npz",accepted=[False,True,True,False,True])
r.ROOT=new;r.OLD=old
x,d,u,n,rows=r.arrays("full_band")
assert n==2 and len(x)==3
np.testing.assert_array_equal(rows,[0,2,3])
x,d,u,n,rows=r.arrays("full_band",final=True)
np.testing.assert_array_equal(rows,[2,4])
assert len(x)==2
x,d,u,n,rows=r.arrays("full_r10")
assert n==3 and len(x)==4
x,d,u,n,rows=r.arrays("full_r10",final=True)
np.testing.assert_array_equal(rows,[2,3,4])
print("matched physical prior and unchanged original cohort passed")
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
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
    assert "unchanged original cohort passed" in result.stdout
