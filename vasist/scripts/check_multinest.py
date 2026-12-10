"""Native/MPI validation on a 2D Gaussian, not an atmospheric retrieval result."""
import json
from pathlib import Path
import tempfile
import numpy as np
from mpi4py import MPI
import pymultinest

comm=MPI.COMM_WORLD
directory=comm.bcast(tempfile.mkdtemp(prefix='vasist-mn-check-') if comm.rank==0 else None,root=0)
def prior(cube,ndim,nparams):
    for i in range(ndim):cube[i]=-5+10*cube[i]
def likelihood(cube,ndim,nparams):
    return -.5*sum(cube[i]**2 for i in range(ndim))
pymultinest.run(likelihood,prior,2,n_live_points=64,evidence_tolerance=.5,
               outputfiles_basename=directory+'/check-',resume=False,verbose=False,seed=42)
if comm.rank==0:
    analyzer=pymultinest.Analyzer(2,outputfiles_basename=directory+'/check-')
    x=analyzer.get_equal_weighted_posterior()[:,:2]
    assert np.max(abs(x.mean(0)))<.5, x.mean(0)
    assert np.all((x.std(0)>.6)&(x.std(0)<1.4)), x.std(0)
    print(json.dumps(dict(validation_only=True,mpi_ranks=comm.size,samples=len(x),
                         mean=x.mean(0).tolist(),std=x.std(0).tolist(),passed=True)))
    import shutil
    shutil.rmtree(directory)
