"""Deterministic, resumable process-parallel simulation with one BLAS thread per worker."""
import concurrent.futures as cf
import multiprocessing as mp
import json
import os
from pathlib import Path
import time
import h5py
import numpy as np
from .settings import BENCHMARK, SCALE, prior, dump, digest

_SIM = None

def initialize(input_data, resolution):
    global _SIM
    from .simulator import Simulator
    _SIM = Simulator(input_data, resolution)

def simulate_job(job):
    index, theta = job
    try:
        wavelength, flux = _SIM(theta)
        return index, theta, wavelength, flux, None
    except Exception as exc:
        return index, theta, None, None, repr(exc)

def predictive_job(job):
    from .settings import LOWER,UPPER
    index,theta,pressure,wave=job
    try:
        if np.any((theta<LOWER)|(theta>UPPER)):
            raise ValueError('posterior draw outside prior')
        w,cloudy=_SIM(theta)
        clear_theta=theta.copy(); clear_theta[3:5]=-10
        wc,clear=_SIM(clear_theta)
        temperature=_SIM.pt(theta,pressure)
        if not (np.array_equal(w,wave) and np.array_equal(wc,wave)):
            raise ValueError('predictive grid changed')
        if not np.isfinite(temperature).all(): raise ValueError('invalid PT')
        return index,cloudy,clear,temperature,None
    except Exception as exc:
        return index,None,None,None,repr(exc)

def generate(args):
    from .simulator import Simulator
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.workers <= 30:
        raise ValueError('workers must be between 1 and 30')
    # Initialize serially: download/cache missing inputs before worker startup.
    sim = Simulator(args.input_data, args.resolution)
    wavelength, reference = sim(BENCHMARK)
    rng = np.random.default_rng(args.seed)
    theta = prior(rng, args.samples)
    splits = np.zeros(args.samples, dtype=np.uint8)
    perm = rng.permutation(args.samples)
    splits[perm[int(.9*args.samples):int(.99*args.samples)]] = 1
    splits[perm[int(.99*args.samples):]] = 2
    identity = dict(samples=args.samples, seed=args.seed, resolution=args.resolution,
                    input_data=str(Path(args.input_data).resolve()), bins=len(wavelength),
                    backend='petitRADTRANS3', scale=SCALE)
    manifest=Path(args.input_data)/'manifest.json'
    if not manifest.exists(): raise ValueError('Run prepare first to hash and record the opacity tables')
    identity.update(opacity_manifest_sha256=digest(manifest),
                    simulator_sha256=digest(Path(__file__).with_name('simulator.py')),
                    settings_sha256=digest(Path(__file__).with_name('settings.py')))
    target = out/'spectra.h5'
    if target.exists():
        with h5py.File(target, 'r') as f:
            if json.loads(f.attrs['identity']) != identity:
                raise ValueError('Existing data have a different configuration; use another --out directory')
    else:
        with h5py.File(target, 'w') as f:
            f.attrs['identity'] = json.dumps(identity)
            f.create_dataset('theta', data=theta.astype('f4'))
            f.create_dataset('split', data=splits)
            f.create_dataset('wavelength_um', data=wavelength)
            f.create_dataset('benchmark_flux', data=reference)
            f.create_dataset('flux', shape=(args.samples,len(wavelength)), dtype='f4', fillvalue=np.nan)
            f.create_dataset('status', shape=(args.samples,), dtype='i1', fillvalue=0)
    with h5py.File(target, 'r') as f:
        pending = np.flatnonzero(f['status'][:] == 0)
    completed = args.samples - len(pending)
    started = time.time()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
            initializer=initialize, initargs=(args.input_data,args.resolution)) as executor:
        jobs = ((int(i),theta[i]) for i in pending)
        # map preserves indices; bounded buffers avoid queuing 12 million arrays.
        # Submit only worker-sized chunks on Python versions without map(buffersize=...).
        import itertools
        with h5py.File(target, 'r+') as f, (out/'failures.jsonl').open('a') as log:
            while batch := list(itertools.islice(jobs, args.workers*4)):
                for i,t,w,x,error in executor.map(simulate_job, batch):
                    if error is None and np.array_equal(w, wavelength):
                        f['flux'][i] = x*SCALE
                        f['status'][i] = 1
                    else:
                        f['status'][i] = -1
                        log.write(json.dumps(dict(index=i,theta=t.tolist(),error=error or 'grid mismatch'))+'\n')
                    f.flush()
                completed += len(batch)
                print(f"finished {completed}/{args.samples}", flush=True)
            status = f['status'][:]
    report = dict(identity, successful=int((status==1).sum()), failed=int((status==-1).sum()),
                  elapsed_seconds=time.time()-started, workers=args.workers)
    dump(out/'generation.json', report)
    if report['failed']:
        print('WARNING: failed simulations recorded; exclusion changes the effective prior. See failures.jsonl.')
    print(json.dumps(report, indent=2))
