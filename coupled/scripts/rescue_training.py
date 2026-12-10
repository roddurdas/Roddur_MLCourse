"""Matched encoder fits, selection and fresh-test evaluation for the follow-up."""

# ruff: noqa: E402, E501
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import rescue_experiments as study
import torch
from scipy.special import expit, logit
from zuko.flows import NSF

from coupled_retrieval.data.rescue_model import passband_radius
from coupled_retrieval.data.review_model import (
    decode,
)
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT, OLD = study.ROOT, study.OLD
torch.set_num_threads(1)
DEVICE = torch.device(os.environ.get("COUPLED_RESCUE_DEVICE", "cpu"))
if DEVICE.type == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but this interpreter has no CUDA support")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def arrays(problem, final=False):
    """Return only the requested fitting or final rows, before preprocessing."""
    if problem.startswith("control"):
        data = np.load(ROOT / "data" / f"{problem}.npz")
        mask = data["split"] == 3 if final else data["split"] < 2
        unit, sc, depth = data["unit"][mask], data["scalars"][mask], data["observed"][mask]
        ntrain = 10000
        rows = np.flatnonzero(mask)
        return sc, depth, unit, ntrain, rows
    if final:
        data = np.load(ROOT / "data/full_fresh.npz")
        mask = data["split"] == 3
        if problem == "full_band":
            mask &= np.load(ROOT / "data/compact_fresh.npz")["accepted"]
        full = data["unit"][mask]
        sc, depth = data["scalars"][mask].copy(), data["observed"][mask]
        noiseless = data["depth"][mask]
        rows = np.flatnonzero(mask)
    else:
        data = np.load(OLD / "data/design.npz")
        mask = data["split"] < 2
        if problem == "full_band":
            mask &= np.load(ROOT / "data/compact_original.npz")["accepted"]
        full = data["unit"][mask]
        sc = data["scalars"][mask].copy()
        noiseless = np.load(OLD / "data/prt_spectra.npz")["noiseless"][mask]
        depth = noiseless + data["spectral_noise"][mask]
        rows = np.flatnonzero(mask)
    if problem == "full_band":
        r10 = decode(full)["radius"]
        sc[:, 1] = passband_radius(noiseless, study.base.EDGES) * (sc[:, 1] / r10)
    ntrain = int(np.sum((data["split"] == 0) & mask)) if not final else 0
    return sc, depth, full[:, 1:], ntrain, rows


def fit_statistics(scalars, depths, targets):
    weight = 1 / study.base.SIGMA**2
    continuum = (depths * weight).sum(1) / weight.sum()
    residual = (depths - continuum[:, None]) / study.base.SIGMA
    z = logit(targets)
    result = {}
    for key, x in (("scalar", scalars), ("depth", depths), ("continuum", continuum[:, None]), ("residual", residual), ("target", z)):
        result[key + "_mean"] = x.mean(0).tolist()
        result[key + "_scale"] = np.where(x.std(0) > 1e-7, x.std(0), 1).tolist()
    return result


def transform(scalars, depths, targets, stats, encoder, mode="joint"):
    scalar = (scalars - stats["scalar_mean"]) / stats["scalar_scale"]
    normalized = (depths - stats["depth_mean"]) / stats["depth_scale"]
    if encoder == "cnn":
        wave = (np.log(study.base.WAVE) - np.log(study.base.WAVE).mean()) / np.log(study.base.WAVE).std()
        sp = np.stack((normalized, np.zeros_like(depths), np.ones_like(depths), np.broadcast_to(wave, depths.shape)), axis=1)
        if mode == "bulk":
            sp[:] = 0
        features = np.column_stack((scalar, sp.reshape(len(sp), -1)))
    elif encoder == "flat":
        if mode == "bulk":
            normalized[:] = 0
        features = np.column_stack((scalar, normalized))
    else:
        weight = 1 / study.base.SIGMA**2
        c = (depths * weight).sum(1) / weight.sum()
        residual = (depths - c[:, None]) / study.base.SIGMA
        residual = (residual - stats["residual_mean"]) / stats["residual_scale"]
        c = (c[:, None] - stats["continuum_mean"]) / stats["continuum_scale"]
        if mode == "bulk":
            residual[:] = 0
            c[:] = 0
        features = np.column_stack((scalar, c, residual))
    z = (logit(targets) - stats["target_mean"]) / stats["target_scale"]
    return torch.tensor(features, dtype=torch.float32), torch.tensor(z, dtype=torch.float32)


class Posterior(torch.nn.Module):
    def __init__(self, dimensions, encoder):
        super().__init__()
        self.kind = encoder
        if encoder == "cnn":
            self.encoder = study.base.ReviewEncoder()
        else:
            size = 104 if encoder == "flat" else 105
            self.encoder = torch.nn.Sequential(torch.nn.Linear(size, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Dropout(.05))
        self.flow = NSF(dimensions, context=128, transforms=6, passes=2, bins=8, hidden_features=(128, 128))

    def distribution(self, features):
        if self.kind == "cnn":
            context = self.encoder(features[:, :4], features[:, 4:].reshape(-1, 4, 100))
        else:
            context = self.encoder(features)
        return self.flow(context)


def run_name(problem, encoder, mode, seed):
    return f"{problem}_{encoder}_{mode}_seed{seed}"


def train(problem, encoder, mode, seed, epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    name = run_name(problem, encoder, mode, seed)
    directory = ROOT / "runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "validation.json").exists():
        print("REUSED", name, flush=True)
        return
    sc, depth, unit, ntrain, _ = arrays(problem)
    stats = fit_statistics(sc[:ntrain], depth[:ntrain], unit[:ntrain])
    x, y = transform(sc, depth, unit, stats, encoder, mode)
    model = Posterior(unit.shape[1], encoder).to(DEVICE)
    x, y = x.to(DEVICE), y.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    maximum = epochs if epochs is not None else (200 if problem.startswith("control") else 160)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, maximum, eta_min=5e-6)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, wait = math.inf, None, 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, maximum + 1):
        model.train()
        total = 0
        for idx in torch.randperm(ntrain, generator=generator).split(256):
            idx = idx.to(DEVICE)
            optimizer.zero_grad()
            loss = -model.distribution(x[idx]).log_prob(y[idx]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss in {name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        values = []
        with torch.no_grad():
            for idx in torch.arange(ntrain, len(x)).split(256):
                idx = idx.to(DEVICE)
                values.extend((-model.distribution(x[idx]).log_prob(y[idx])).tolist())
        val = float(np.mean(values))
        history.append(dict(epoch=epoch, train_nll=total / ntrain, validation_nll=val))
        if epoch % 10 == 0 or epoch == 1:
            print(name, json.dumps(history[-1]), flush=True)
        if val < best - 1e-5:
            best, best_epoch, best_state, wait = val, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        scheduler.step()
        if epoch >= 40 and wait >= 25:
            break
    model.load_state_dict(best_state)
    validation_unit_nll = best + float(np.mean(np.sum(np.log(stats["target_scale"]) + np.log(unit[ntrain:]) + np.log1p(-unit[ntrain:]), axis=1)))
    checkpoint = dict(state_dict={k:v.detach().cpu() for k,v in best_state.items()}, stats=stats, dimensions=unit.shape[1], encoder=encoder, problem=problem, mode=mode, seed=seed, training_device=str(DEVICE), torch_version=str(torch.__version__))
    torch.save(checkpoint, directory / "best_model.pt")
    report = dict(name=name, problem=problem, encoder=encoder, mode=mode, seed=seed, dimensions=unit.shape[1], best_epoch=best_epoch, epochs=len(history), validation_nll=best, validation_unit_nll=validation_unit_nll, parameters=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter() - start, training_device=str(DEVICE), torch_version=str(torch.__version__), final_test_evaluated=False, training_rows=ntrain, validation_rows=len(x) - ntrain, checkpoint_sha256=sha256_file(directory / "best_model.pt"))
    write_json_atomic(dict(history=history), directory / "history.json")
    write_json_atomic(report, directory / "validation.json")
    print("TRAINED", json.dumps(report), flush=True)


def select_encoder(problem):
    records = []
    for encoder in ("cnn", "flat", "shape"):
        paths = [ROOT / "runs" / run_name(problem, encoder, "joint", seed) / "validation.json" for seed in (42, 43, 44)]
        if not all(p.exists() for p in paths):
            return None
        rows = [json.loads(p.read_text()) for p in paths]
        records.append(dict(encoder=encoder, mean_validation_nll=float(np.mean([r["validation_nll"] for r in rows])), seeds=[42, 43, 44]))
    selected = min(records, key=lambda r: r["mean_validation_nll"])["encoder"]
    report = dict(problem=problem, selected_encoder=selected, candidates=records, rule="Lowest mean validation NLL across all three seeds, before opening fresh final tests")
    write_json_atomic(report, ROOT / "evidence" / f"selection_{problem}.json")
    return selected


def load_model(directory):
    saved = torch.load(directory / "best_model.pt", weights_only=True, map_location="cpu")
    model = Posterior(saved["dimensions"], saved["encoder"])
    model.load_state_dict(saved["state_dict"])
    model = model.to(DEVICE)
    model.eval()
    return model, saved


def evaluate(directory, draws=512):
    if (directory / "metrics.json").exists():
        return json.loads((directory / "metrics.json").read_text())
    started = time.perf_counter()
    model, saved = load_model(directory)
    problem, encoder, mode, seed = [saved[k] for k in ("problem", "encoder", "mode", "seed")]
    sc, depth, unit, _, rows = arrays(problem, final=True)
    x, y = transform(sc, depth, unit, saved["stats"], encoder, mode)
    x, y = x.to(DEVICE), y.to(DEVICE)
    samples, lp = [], []
    torch.manual_seed(seed + 303000)
    with torch.no_grad():
        for ids in torch.arange(len(x)).split(16):
            ids = ids.to(DEVICE)
            dist = model.distribution(x[ids])
            lp.extend(dist.log_prob(y[ids]).tolist())
            z = dist.sample((draws,)).transpose(0, 1).cpu().numpy()
            samples.append(expit(z * saved["stats"]["target_scale"] + saved["stats"]["target_mean"]))
            if (int(ids[-1]) + 1) % 256 == 0:
                print("SAMPLED", directory.name, int(ids[-1]) + 1, flush=True)
    samples = np.concatenate(samples)
    report, ranks = study.base.diagnostics(samples, unit, seed + 404000)
    jacobian = np.sum(np.log(saved["stats"]["target_scale"]) + np.log(unit) + np.log1p(-unit), axis=1)
    log_prob_unit = np.array(lp) - jacobian
    report.update(name=directory.name, problem=problem, encoder=encoder, mode=mode, seed=seed, test_nll_unit=float(-log_prob_unit.mean()), evaluation_seconds=time.perf_counter() - started, posterior_finite=bool(np.isfinite(samples).all()), posterior_unit_bounds=bool(np.all((samples >= 0) & (samples <= 1))), final_rows=rows.tolist(), final_test_population="Fresh independent native pRT cases, never used for fitting or encoder selection")
    np.savez_compressed(directory / "posterior.npz", sample_unit=samples.astype(np.float32), truth_unit=unit, final_rows=rows, ranks=ranks, log_prob_unit=log_prob_unit)
    write_json_atomic(report, directory / "metrics.json")
    print("EVALUATED", directory.name, report["calibration_pass"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "select", "evaluate"])
    parser.add_argument("--problem", default="full_r10")
    parser.add_argument("--encoder", default="cnn")
    parser.add_argument("--mode", default="joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if args.command == "train":
        train(args.problem, args.encoder, args.mode, args.seed, args.epochs)
    elif args.command == "select":
        print(select_encoder(args.problem))
    else:
        evaluate(ROOT / "runs" / run_name(args.problem, args.encoder, args.mode, args.seed))


if __name__ == "__main__":
    main()
