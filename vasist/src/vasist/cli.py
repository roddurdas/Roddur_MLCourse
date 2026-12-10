"""Reproduction CLI. Run from the repository root; no Slurm or wandb needed."""
import argparse
from .settings import SIGMA_CODE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('doctor'); d.add_argument('--probe',action='store_true')
    d.add_argument('--input-data',default='data/input_data'); d.add_argument('--out',default='results/environment.json')
    from .prepare import doctor,prepare
    d.set_defaults(func=doctor)
    a=sub.add_parser('prepare'); a.add_argument('--input-data',default='data/input_data')
    a.add_argument('--out',default='results/preparation'); a.set_defaults(func=prepare)
    g=sub.add_parser('generate'); g.add_argument('--input-data',default='data/input_data')
    g.add_argument('--resolution',type=int,default=400); g.add_argument('--samples',type=int,default=10000)
    g.add_argument('--workers',type=int,default=30); g.add_argument('--seed',type=int,default=20261120)
    g.add_argument('--out',default='data/pilot')
    from .data import generate
    g.set_defaults(func=generate)
    t=sub.add_parser('train'); t.add_argument('--data',default='data/pilot/spectra.h5')
    t.add_argument('--out',default='runs/pilot'); t.add_argument('--device',default='cpu')
    t.add_argument('--threads',type=int,default=30); t.add_argument('--epochs',type=int,default=1024)
    t.add_argument('--steps',type=int,default=1024); t.add_argument('--validation-steps',type=int,default=256)
    t.add_argument('--batch-size',type=int,default=2048); t.add_argument('--seed',type=int,default=20261120)
    t.add_argument('--sigma',type=float,default=SIGMA_CODE); t.add_argument('--compact',action='store_true')
    t.add_argument('--resume',action='store_true')
    from .training import train
    t.set_defaults(func=train)
    e=sub.add_parser('evaluate'); e.add_argument('--data',default='data/pilot/spectra.h5')
    e.add_argument('--checkpoint',default='runs/pilot/best.pt'); e.add_argument('--out',default='results/pilot')
    e.add_argument('--input-data',default='data/input_data'); e.add_argument('--device',default='cpu')
    e.add_argument('--threads',type=int,default=30); e.add_argument('--seed',type=int,default=20261121)
    e.add_argument('--posterior-samples',type=int,default=30740)
    e.add_argument('--predictive-samples',type=int,default=256)
    e.add_argument('--predictive-workers',type=int,default=30)
    e.add_argument('--coverage-cases',type=int,default=1000); e.add_argument('--coverage-samples',type=int,default=1024)
    e.add_argument('--multinest',default=None); e.add_argument('--skip-spectra',action='store_true')
    from .evaluation import evaluate
    e.set_defaults(func=evaluate)
    n=sub.add_parser('nested'); n.add_argument('--data',default='data/pilot/spectra.h5')
    n.add_argument('--input-data',default='data/input_data'); n.add_argument('--out',default='runs/multinest')
    n.add_argument('--live-points',type=int,default=4000); n.add_argument('--sigma',type=float,default=SIGMA_CODE)
    n.add_argument('--seed',type=int,default=20261121)
    from .nested import nested
    n.set_defaults(func=nested)
    f=sub.add_parser('figures'); f.add_argument('--results',default='results/pilot')
    from .figures import plot_results
    f.set_defaults(func=lambda a: plot_results(a.results))
    s=sub.add_parser('schematics'); s.add_argument('--out',default='results/schematics')
    from .figures import schematics
    s.set_defaults(func=lambda a: schematics(a.out))
    r=sub.add_parser('references'); r.add_argument('--paper',default='../2301.06575v2.pdf')
    from .references import references
    r.set_defaults(func=references)
    args=p.parse_args()
    if hasattr(args,'samples') and args.samples < 100:
        p.error('--samples must be >=100 to populate the 90/9/1 split')
    if hasattr(args,'epochs') and args.epochs < 1: p.error('--epochs must be positive')
    args.func(args)

if __name__=='__main__': main()
