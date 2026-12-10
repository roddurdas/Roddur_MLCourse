"""Held-out joint HPD coverage and physical posterior predictive checks."""
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from scipy.stats import norm
from .settings import BENCHMARK, LOWER, UPPER, SCALE, dump, digest
from .network import load

def event(data, sigma, seed):
    with h5py.File(data,'r') as f:
        wave=f['wavelength_um'][:]; truth=f['benchmark_flux'][:]
    # Same seed and sigma in MultiNest and NPE => identical observed event.
    observed=truth+np.random.default_rng(seed).normal(0,sigma,truth.shape)
    return wave,truth,observed

def evaluate(args):
    if not 1 <= args.threads <= 30: raise ValueError('threads must be 1..30')
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    model,state=load(args.checkpoint,args.device)
    import json
    with h5py.File(args.data,'r') as datafile:
        if json.loads(datafile.attrs['identity']) != state['config']['data_identity']:
            raise ValueError('Evaluation data differ from training data identity')
    sigma=state['config']['sigma_physical']
    wave,truth,observed=event(args.data,sigma,args.seed)
    x=torch.tensor(observed*SCALE,dtype=torch.float32,device=args.device)
    start=time.time()
    with torch.no_grad():
        # Chunk to cap NAF inverse memory requirements.
        posterior=torch.cat([model.sample(x,min(512,args.posterior_samples-i)).cpu()
                            for i in range(0,args.posterior_samples,512)]).numpy()
    elapsed=time.time()-start
    np.savez_compressed(out/'posterior.npz',theta=posterior,truth=BENCHMARK,
                         wavelength_um=wave,flux_truth=truth,observed=observed,sigma=sigma)
    report=dict(backend='pRT3 port',checkpoint=str(args.checkpoint),
                checkpoint_sha256=digest(args.checkpoint),data_identity=state['config']['data_identity'],
                compact=state['compact'],epoch=state['epoch'],posterior_samples=len(posterior),
                posterior_sampling_seconds=elapsed,sigma=sigma,
                out_of_prior_fraction=float(np.any((posterior<LOWER)|(posterior>UPPER),axis=1).mean()),
                noise_seed=args.seed,published_results_reproduced=False)
    with h5py.File(args.data,'r') as f:
        idx=np.flatnonzero((f['status'][:]==1)&(f['split'][:]==2))
        if len(idx)==0: raise ValueError('No held-out test simulations available')
        idx=rng.choice(idx,min(len(idx),args.coverage_cases),replace=False)
        tt=f['theta'][:][idx]; xx=f['flux'][:][idx]
    ranks=[]
    with torch.no_grad():
        for t,f in zip(tt,xx):
            noisy=torch.tensor(f+sigma*SCALE*rng.standard_normal(f.shape),dtype=torch.float32,device=args.device)
            theta=torch.tensor(t,dtype=torch.float32,device=args.device)
            lp_true=model(theta,noisy)
            draws=model.sample(noisy,args.coverage_samples)
            lp=model(draws,noisy.expand(len(draws),-1))
            ranks.append((lp>lp_true).float().mean().item())
    levels=np.linspace(0,1,101); ranks=np.asarray(ranks)
    coverage=(ranks[:,None]<=levels).mean(0)
    n=len(ranks); z=norm.ppf(.975); denominator=1+z*z/n
    center=(coverage+z*z/(2*n))/denominator
    half=z*np.sqrt(coverage*(1-coverage)/n+z*z/(4*n*n))/denominator
    np.savez(out/'coverage.npz',levels=levels,coverage=coverage,ranks=ranks,
             lower=center-half,upper=center+half,test_indices=idx)
    report.update(coverage_cases=n,coverage_mc_draws=args.coverage_samples,
                  coverage_max_abs_deviation=float(abs(coverage-levels).max()))
    if args.multinest:
        nested=np.load(args.multinest)
        if not np.array_equal(nested['observed'],observed) or float(nested['sigma']) != sigma:
            raise ValueError('MultiNest used a different observation or noise model')
        if str(nested['data_identity']) != __import__('json').dumps(state['config']['data_identity'],sort_keys=True):
            raise ValueError('MultiNest used a different simulator/data configuration')
        np.savez_compressed(out/'multinest.npz',theta=nested['theta'])
        report['multinest_comparison']=True
    else:
        report['multinest_comparison']=False
    if not args.skip_spectra:
        workers=getattr(args,'predictive_workers',args.threads)
        if not 1<=workers<=30: raise ValueError('predictive-workers must be 1..30')
        from .simulator import Simulator
        sim=Simulator(args.input_data,state['config']['data_identity']['resolution'])
        pressure=np.logspace(-6,3,154)
        cloudy=[]; clear=[]; temperatures=[]; accepted=[]; failures=[]
        import concurrent.futures as cf
        import multiprocessing as mp
        import os
        from .data import initialize,predictive_job
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
            os.environ[key]='1'
        with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
            initializer=initialize,initargs=(args.input_data,state['config']['data_identity']['resolution'])) as pool:
            jobs=((i,t,pressure,wave) for i,t in enumerate(posterior[:args.predictive_samples]))
            for i,f,fc,temp,error in pool.map(predictive_job,jobs):
                if error is None:
                    cloudy.append(f); clear.append(fc); temperatures.append(temp); accepted.append(i)
                else:
                    failures.append(dict(index=i,error=error))
        dump(out/'predictive_failures.json',failures)
        report.update(predictive_requested=min(len(posterior),args.predictive_samples),predictive_valid=len(cloudy))
        if not cloudy: raise ValueError('All posterior predictive simulations failed; see predictive_failures.json')
        np.savez_compressed(out/'predictive.npz',cloudy=np.stack(cloudy),cloudless=np.stack(clear),
                            temperature=np.stack(temperatures),pressure_bar=pressure,
                            temperature_truth=sim.pt(BENCHMARK,pressure),accepted_indices=accepted)
    dump(out/'evaluation.json',report)
    from .figures import plot_results
    plot_results(out)
