"""Measure CPU scaling of one full-network training step on real pilot spectra.

This is an engineering timing, not a trained retrieval or paper result.
"""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
import torch
from vasist.network import Estimator
from vasist.settings import SCALE,SIGMA_CODE

p=argparse.ArgumentParser();p.add_argument('--data',default='data/smoke/spectra.h5')
p.add_argument('--out',default='results/cpu_scaling.json');p.add_argument('--threads',default='1,4,8,16,30')
a=p.parse_args()
with h5py.File(a.data) as f:
    theta=torch.tensor(f['theta'][:]);flux=torch.tensor(f['flux'][:])
results=[]
for threads in map(int,a.threads.split(',')):
    if not 1<=threads<=30:raise ValueError('Thread count must be 1..30')
    torch.set_num_threads(threads);torch.manual_seed(42)
    model=Estimator(flux.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    seconds=[]
    for _ in range(2):
        idx=torch.randint(len(theta),(2048,));x=flux[idx]+SIGMA_CODE*SCALE*torch.randn(2048,flux.shape[1])
        start=time.perf_counter();optimizer.zero_grad();loss=-model(theta[idx],x).mean();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        seconds.append(time.perf_counter()-start)
    row=dict(threads=threads,seconds=seconds,warm_seconds=seconds[-1]);results.append(row)
    print(json.dumps(row),flush=True)
    del model,optimizer
best=min(results,key=lambda r:r['warm_seconds'])
Path(a.out).write_text(json.dumps(dict(validation_only=True,batch_size=2048,model='full modern NAF',
    measurements=results,best_threads=best['threads'],
    estimated_training_days_excluding_validation=best['warm_seconds']*1024*1024/86400,
    caveat='Two steps per thread count on pilot spectra, concurrent pilot evaluation; hardware-specific extrapolation only'),indent=2)+'\n')
