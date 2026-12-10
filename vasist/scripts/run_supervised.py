"""Persistent sequential reproduction runner with stage logs and atomic status.

Run under with_30_cores.sh. No stage claims published accuracy automatically.
Restarting reuses simulation status, last training checkpoint and MultiNest state.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
def now(): return datetime.now(timezone.utc).isoformat()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',choices=['paper','pilot'],default='paper')
    args=parser.parse_args();os.chdir(ROOT)
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:
        os.environ[key]='1'
    os.environ['PYTHONUNBUFFERED']='1'
    directory=ROOT/'runs'/f'{args.profile}_job';directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    statepath=directory/'status.json'
    state=dict(profile=args.profile,pid=os.getpid(),started_utc=now(),status='running',history=[])
    def status():
        temp=statepath.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(statepath)
    py=sys.executable; base=[py,'-m','vasist.cli']
    profile=args.profile; data=f'data/{profile}/spectra.h5'; run=f'runs/{profile}'
    stages=[('prepare',base+['prepare']),
            ('generate',base+['generate','--samples',str(12000000 if profile=='paper' else 10000),
                             '--workers','30','--out',f'data/{profile}'])]
    threads=os.environ.get('VASIST_TORCH_THREADS','30')
    if not 1<=int(threads)<=30:raise ValueError('VASIST_TORCH_THREADS must be 1..30')
    train=base+['train','--data',data,'--out',run,'--threads',threads]
    if (ROOT/run/'last.pt').exists():train+=['--resume']
    if profile=='pilot':train+=['--compact','--epochs','64','--steps','64','--validation-steps','16','--batch-size','256']
    stages.append(('train',train))
    evaluate=base+['evaluate','--data',data,'--checkpoint',run+'/best.pt','--out',f'results/{profile}',
                   '--threads',threads,'--predictive-workers','30']
    if profile=='pilot':evaluate+=['--posterior-samples','4096','--predictive-samples','64',
                                   '--coverage-cases','100','--coverage-samples','256']
    stages += [('evaluate_npe',evaluate),('schematics',base+['schematics'])]
    if profile=='paper':
        mpi=os.environ.get('VASIST_MPIEXEC','mpiexec')
        stages.append(('multinest',[mpi,'--bind-to','none','-n','30',*base,'nested','--data',data,'--out','runs/multinest']))
        stages.append(('evaluate_comparison',evaluate+['--multinest','runs/multinest/posterior.npz']))
    status()
    for name,command in stages:
        entry=dict(stage=name,command=command,started_utc=now(),log=str(directory/f'{name}.log'))
        state['stage']=name;state['history'].append(entry);status()
        with (directory/f'{name}.log').open('a') as output:
            process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT)
            entry['child_pid']=process.pid;status()
            code=process.wait()
        entry.update(exit_code=code,finished_utc=now());status()
        if code:
            state.update(status='failed',finished_utc=now());status();return code
    state.update(status='finished',finished_utc=now(),published_accuracy_verified=False);status();return 0

if __name__=='__main__':sys.exit(main())
