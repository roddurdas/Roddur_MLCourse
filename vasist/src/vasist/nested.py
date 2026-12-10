"""Real MultiNest baseline; 4000 live points, efficiency .8 (paper Sec. 3.3)."""
from pathlib import Path
import json
import time
import h5py
import numpy as np
from .settings import LOWER,UPPER,dump
from .evaluation import event

def nested(args):
    import pymultinest
    try:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
        rank,size=comm.rank,comm.size
    except ImportError:
        comm=None; rank,size=0,1
    if size>30: raise ValueError('At most 30 MPI ranks are allowed')
    from .simulator import Simulator
    with h5py.File(args.data,'r') as f: identity=json.loads(f.attrs['identity'])
    wave,truth,observed=event(args.data,args.sigma,args.seed)
    sim=Simulator(args.input_data,identity['resolution'])
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    config=dict(sigma=args.sigma,seed=args.seed,data_identity=identity,
                live_points=args.live_points,sampling_efficiency=.8,evidence_tolerance=.5)
    configpath=out/'config.json'
    error=None
    if rank==0 and configpath.exists():
        try:
            if json.loads(configpath.read_text())!=config:
                error='Existing MultiNest run has a different configuration'
        except Exception as exc: error=repr(exc)
    if comm is not None: error=comm.bcast(error,root=0)
    if error: raise ValueError(error)
    if rank==0: dump(configpath,config)
    if comm is not None: comm.Barrier()
    counts=np.zeros(2,dtype=np.int64)
    def prior(cube,ndim,nparams):
        for i in range(16): cube[i]=LOWER[i]+cube[i]*(UPPER[i]-LOWER[i])
    def likelihood(cube,ndim,nparams):
        counts[0]+=1
        try:
            w,flux=sim(np.array([cube[i] for i in range(16)]))
            if not np.array_equal(w,wave):
                counts[1]+=1
                return -1e100
            residual=(observed-flux)/args.sigma
            return -.5*np.sum(residual**2+np.log(2*np.pi*args.sigma**2))
        except (ValueError,FloatingPointError):
            counts[1]+=1
            return -1e100
    prefix=str(out.resolve()/'mn-')
    start=time.time()
    pymultinest.run(likelihood,prior,16,outputfiles_basename=prefix,resume=True,
                   n_live_points=args.live_points,sampling_efficiency=.8,
                   evidence_tolerance=.5,seed=args.seed,verbose=True)
    if comm is not None: counts=comm.reduce(counts,op=MPI.SUM,root=0)
    if rank!=0: return
    analyzer=pymultinest.Analyzer(16,outputfiles_basename=prefix)
    posterior=analyzer.get_equal_weighted_posterior()[:,:16]
    np.savez_compressed(out/'posterior.npz',theta=posterior,observed=observed,
                        sigma=args.sigma,data_identity=json.dumps(identity,sort_keys=True))
    dump(out/'statistics.json',dict(seconds=time.time()-start,mpi_ranks=size,
         likelihood_calls=int(counts[0]),invalid_model_calls=int(counts[1]),statistics=analyzer.get_stats()))
