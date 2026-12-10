"""Local AdamW training, validation, resumable optimizer/scheduler/RNG checkpoints."""
from pathlib import Path
import csv
import json
import time
import h5py
import numpy as np
import torch
from .network import Estimator
from .settings import SCALE, dump, digest

def train(args):
    if not 1 <= args.threads <= 30:
        raise ValueError('threads must be 1..30')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.data, 'r') as f:
        good = f['status'][:]==1
        split = f['split'][:]
        theta = torch.from_numpy(f['theta'][:])
        flux = torch.from_numpy(f['flux'][:])
        identity = json.loads(f.attrs['identity'])
    train_idx, val_idx = np.flatnonzero(good & (split==0)), np.flatnonzero(good & (split==1))
    if min(len(train_idx), len(val_idx)) < 2:
        raise ValueError('Need at least two valid train and validation spectra')
    model = Estimator(flux.shape[1], args.compact).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5,
                           patience=32, min_lr=1e-6, threshold=.01, threshold_mode='abs')
    start, best = 0, float('inf')
    config = dict(vars(args)); config.pop('func',None)
    config['data_identity'] = identity
    config['sigma_physical'] = args.sigma
    if args.resume:
        state = torch.load(out/'last.pt', map_location=args.device, weights_only=False)
        for key in ('compact', 'sigma_physical','data_identity','batch_size','steps','seed'):
            if state['config'][key] != config[key]:
                raise ValueError(f'Resume configuration changed: {key}')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best = state['epoch']+1, state['best']
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'].cpu())
        if args.device.startswith('cuda') and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    if start>=args.epochs:
        print(f'Checkpoint already reached epoch {start}; requested {args.epochs}. Nothing to train.')
        return
    dump(out/'config.json', config)
    logpath = out/'loss.csv'
    if logpath.exists() and not args.resume:
        raise ValueError('Run exists; use --resume or another --out')
    with logpath.open('a', newline='') as log:
        writer = csv.writer(log,lineterminator='\n')
        if start == 0: writer.writerow(['epoch','train_nll','valid_nll','learning_rate','seconds'])
        for epoch in range(start,args.epochs):
            t0 = time.time(); model.train(); losses=[]
            for _ in range(args.steps):
                idx = rng.choice(train_idx, args.batch_size, replace=True)
                clean = flux[idx].to(args.device)
                noisy = clean + args.sigma*SCALE*torch.randn_like(clean)
                loss = -model(theta[idx].to(args.device), noisy).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss; stop instead of silently skipping')
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step(); losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                vals=[]
                for _ in range(args.validation_steps):
                    idx = rng.choice(val_idx,args.batch_size,replace=True)
                    clean = flux[idx].to(args.device)
                    x = clean+args.sigma*SCALE*torch.randn_like(clean)
                    vals.append((-model(theta[idx].to(args.device),x).mean()).item())
            valid = float(np.mean(vals))
            if not np.isfinite(valid): raise FloatingPointError('Nonfinite validation loss')
            scheduler.step(valid)
            improved = valid < best
            best = min(best,valid)
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         epoch=epoch,best=best,bins=flux.shape[1],compact=args.compact,config=config,
                         numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            temp = out/'last.tmp'; torch.save(state,temp); temp.replace(out/'last.pt')
            if improved: torch.save(state,out/'best.pt')
            row=[epoch,float(np.mean(losses)),valid,optimizer.param_groups[0]['lr'],time.time()-t0]
            writer.writerow(row); log.flush(); print(row,flush=True)
            if optimizer.param_groups[0]['lr'] <= 1e-6: break
    dump(out/'training_result.json',dict(last_epoch=epoch,best_validation_nll=best,
           checkpoint_sha256=digest(out/'last.pt'),status='trained; accuracy requires independent evaluation'))
