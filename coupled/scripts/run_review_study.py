"""Reproducible October review experiments, with resumable independent jobs."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

# Set before numerical imports. One process owns one numerical CPU thread.
for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.special import expit, logit

from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.review_model import (
    MOLAR_MASSES,
    TARGET_NAMES,
    accepted_prior,
    analytic_depth,
    decode,
    log_likelihood,
)
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT = Path(
    os.environ.get(
        "COUPLED_REVIEW_OUTPUT",
        str(Path(__file__).resolve().parents[2] / "presentation3_results_2026-10-26"),
    )
)
OPACITIES = Path(
    os.environ.get(
        "COUPLED_PRT_INPUT",
        str(
            Path(__file__).resolve().parents[2]
            / "midway_presentation_2026-10-05/input_data"
        ),
    )
)
LINES = [
    "1H2-16O__HITEMP.R1000_0.1-250mu",
    "12C-16O2__UCL-4000.R1000_0.3-50mu",
    "12C-1H4__YT34to10.R1000_0.3-50mu",
]
CIA = [
    "H2--H2-NatAbund__BoRi.R831_0.6-250mu",
    "H2--He-NatAbund__BoRi.DeltaWavenumber2_0.5-500mu",
]
RT = None
RESPONSE = None
NATIVE_WAVE = None
EDGES = np.geomspace(0.605, 5.28, 101)
WAVE = np.sqrt(EDGES[:-1] * EDGES[1:])
SIGMA = np.sqrt(20**2 + 50**2 * WAVE)


def init_prt():
    global RT
    from petitRADTRANS.config import petitradtrans_config_parser as config

    from coupled_retrieval.data.petitradtrans_adapter import setup_petitradtrans

    config_dir = ROOT / "data" / "prt_config"
    # Parent creates the shared read-only config before worker launch.
    config_path = config_dir / "petitradtrans_config_file.ini"
    type(config)._directory = str(config_dir)
    type(config)._config_file = str(config_path)
    config._directory = str(config_dir)
    config._config_file = str(config_path)
    config.load()
    RT = setup_petitradtrans(
        np.array([0.6, 5.3]),
        LINES,
        path_input_data=OPACITIES,
        pressure_grid_bar=np.geomspace(1e-6, 100, 100),
        gas_continuum_contributors=CIA,
    )


def prt_chunk(job):
    global RESPONSE, NATIVE_WAVE
    from coupled_retrieval.data.petitradtrans_adapter import compute_tp_profile

    start, unit = job
    p = decode(unit)
    depth = np.full((len(unit), 100), np.nan)
    failures = []
    elapsed = time.perf_counter()
    pressure = np.geomspace(1e-6, 100, 100)
    for i in range(len(unit)):
        try:
            fractions = p["vmr"][i] * MOLAR_MASSES / p["mu"][i]
            abundance = {
                name: np.full(100, value)
                for name, value in zip(
                    ["H2", "He", *LINES, "N2"], fractions, strict=True
                )
            }
            tp = compute_tp_profile(
                p["teq"][i],
                p["kappa"][i],
                p["gamma"][i],
                pressure,
                p["gravity"][i],
                100.0,
            )
            wave_cm, radius_cm, _ = RT.calculate_transit_radii(
                temperatures=tp,
                mass_fractions=abundance,
                mean_molar_masses=np.full(100, p["mu"][i]),
                reference_gravity=p["gravity"][i],
                reference_pressure=10.0,
                planet_radius=p["radius"][i] * 6.371e8,
                opaque_cloud_top_pressure=p["cloud"][i],
            )
            order = np.argsort(wave_cm)
            wave = np.asarray(wave_cm)[order] * 1e4
            if RESPONSE is None:
                NATIVE_WAVE = wave
                RESPONSE = bin_response_matrix(wave, EDGES[:-1], EDGES[1:])
            np.testing.assert_array_equal(wave, NATIVE_WAVE)
            native = 1e6 * (np.asarray(radius_cm)[order] / (0.45 * 6.957e10)) ** 2
            depth[i] = RESPONSE @ native
            if not np.all(np.isfinite(depth[i])):
                raise FloatingPointError("Nonfinite pRT depth")
        except Exception as error:
            failures.append(dict(row=int(start + i), error=repr(error)))
    destination = ROOT / "data" / "prt_chunks" / f"chunk_{start:06d}.npz"
    np.savez_compressed(destination, start=start, depth=depth)
    write_json_atomic(
        dict(
            start=start,
            count=len(unit),
            seconds=time.perf_counter() - elapsed,
            failures=failures,
        ),
        destination.with_suffix(".json"),
    )
    return start, len(unit), failures


def prepare(count=25000):
    for directory in (
        "data",
        "logs",
        "runs",
        "figures",
        "reports",
        "source",
        "evidence",
    ):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    path = ROOT / "data" / "design.npz"
    if path.exists():
        existing = np.load(path)
        if len(existing["unit"]) != count:
            raise ValueError("Existing design size differs from request")
        manifest = json.loads((ROOT / "data/design_manifest.json").read_text())
        if sha256_file(path) != manifest["design_sha256"]:
            raise ValueError("Existing design checksum no longer matches its manifest")
        return
    unit = accepted_prior(count, 20261026)
    physical = decode(unit)
    native = np.geomspace(0.6, 5.3, 1000)
    response = bin_response_matrix(native, EDGES[:-1], EDGES[1:])
    depths = []
    for start in range(0, count, 500):
        depths.append(analytic_depth(unit[start : start + 500], native) @ response.T)
    noiseless = np.concatenate(depths)
    rng = np.random.default_rng(20261027)
    noise = rng.normal(size=noiseless.shape) * SIGMA
    scalars = np.column_stack(
        (
            physical["mass"] * (1 + 0.05 * rng.normal(size=count)),
            physical["radius"] * (1 + 0.02 * rng.normal(size=count)),
            np.full(count, np.log(0.05)),
            np.full(count, np.log(0.02)),
        )
    )
    # IID design order is independent of the split; nested train prefixes are fixed.
    split = np.full(count, 0, dtype=np.uint8)
    split[-5000:-2000] = 1
    split[-2000:] = 2
    np.savez_compressed(
        path,
        unit=unit,
        scalars=scalars,
        noiseless_analytic=noiseless,
        analytic=noiseless + noise,
        spectral_noise=noise,
        split=split,
        wavelength=WAVE,
        bin_edges=EDGES,
        sigma=SIGMA,
    )
    write_json_atomic(
        dict(
            count=count,
            seed=20261026,
            iid=True,
            target_names=list(TARGET_NAMES),
            design_sha256=sha256_file(path),
            reference_pressure_bar=10.0,
            stellar_radius_solar=0.45,
            training=int(sum(split == 0)),
            validation=int(sum(split == 1)),
            test=int(sum(split == 2)),
            contract=(
                "Radius-selected prior, surrogate radius at 10 bar; "
                "age replaces free reference radius"
            ),
            bin_response=(
                "Top-hat response, piecewise-linear depth integration; "
                "constant stellar flux"
            ),
            note=(
                "Twelve continuous targets plus marginalized mass. "
                "No archived PoC model is reused."
            ),
        ),
        ROOT / "data/design_manifest.json",
    )


def generate_prt(workers=8, limit=None):
    manifest_path = ROOT / "data/prt_manifest.json"
    if limit is None and manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if saved.get("rows") == 25000 and saved.get("finite_rows") == 25000:
            archive = np.load(ROOT / "data/prt_spectra.npz")
            if str(archive["unit_sha256"]) != sha256_file(ROOT / "data/design.npz"):
                raise ValueError("pRT spectra belong to a different physical design")
            print("Completed pRT dataset reused", flush=True)
            return
    from petitRADTRANS.config import petitradtrans_config_parser as config

    directory = ROOT / "data/prt_config"
    directory.mkdir(exist_ok=True)
    config_path = directory / "petitradtrans_config_file.ini"
    type(config)._directory = str(directory)
    type(config)._config_file = str(config_path)
    config._directory = str(directory)
    config._config_file = str(config_path)
    config.save()
    config.set_input_data_path(str(OPACITIES))
    config.save()
    (ROOT / "data/prt_chunks").mkdir(exist_ok=True)
    unit = np.load(ROOT / "data/design.npz")["unit"]
    if limit is not None:
        unit = unit[:limit]
    jobs = [
        (i, unit[i : i + 100])
        for i in range(0, len(unit), 100)
        if not (ROOT / "data/prt_chunks" / f"chunk_{i:06d}.npz").exists()
    ]
    start = time.perf_counter()
    import multiprocessing as mp

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init_prt
    ) as pool:
        for index, result in enumerate(pool.map(prt_chunk, jobs)):
            print(
                json.dumps(
                    dict(
                        chunk=result,
                        complete=index + 1,
                        total=len(jobs),
                        elapsed=time.perf_counter() - start,
                    )
                ),
                flush=True,
            )
    chunks = [
        np.load(ROOT / "data/prt_chunks" / f"chunk_{i:06d}.npz")["depth"]
        for i in range(0, len(unit), 100)
    ]
    depth = np.concatenate(chunks)
    np.savez_compressed(
        ROOT / "data/prt_spectra.npz",
        noiseless=depth,
        unit_sha256=sha256_file(ROOT / "data/design.npz"),
    )
    write_json_atomic(
        dict(
            rows=len(depth),
            workers=workers,
            seconds=time.perf_counter() - start,
            finite_rows=int(np.isfinite(depth).all(1).sum()),
            opacity_files=[
                dict(path=str(p), sha256=sha256_file(p))
                for p in sorted(OPACITIES.rglob("*.h5"))
            ],
        ),
        ROOT / "data/prt_manifest.json",
    )
    if not np.all(np.isfinite(depth)):
        raise RuntimeError(
            "pRT failures recorded. Training must not silently remove them."
        )


class Posterior(torch.nn.Module):
    def __init__(self, dimensions=12, kind="mdn"):
        super().__init__()
        self.encoder = ReviewEncoder()
        self.dimensions, self.kind = dimensions, kind
        if kind == "mdn":
            n = 1 + dimensions + dimensions * (dimensions + 1) // 2
            self.head = torch.nn.Sequential(
                torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 5 * n)
            )
            self.register_buffer("triangle", torch.tril_indices(dimensions, dimensions))
        else:
            from zuko.flows import NSF

            self.flow = NSF(
                dimensions,
                context=128,
                transforms=5,
                bins=8,
                hidden_features=(128, 128),
            )

    def distribution(self, scalar, spectra):
        context = self.encoder(scalar, spectra)
        if self.kind != "mdn":
            return self.flow(context)
        d = self.dimensions
        raw = self.head(context).reshape(-1, 5, 1 + d + d * (d + 1) // 2)
        tril = torch.zeros((*raw.shape[:2], d, d), device=raw.device)
        tril[..., self.triangle[0], self.triangle[1]] = raw[..., 1 + d :]
        diag = torch.arange(d)
        tril[..., diag, diag] = (
            torch.nn.functional.softplus(tril[..., diag, diag]) + 0.01
        )
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(logits=raw[..., 0]),
            torch.distributions.MultivariateNormal(
                raw[..., 1 : 1 + d], scale_tril=tril
            ),
        )


class ReviewEncoder(torch.nn.Module):
    """Compact shared encoder selected on runtime before test evaluation."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.scalar = nn.Sequential(
            nn.Linear(4, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 16), nn.GELU()
        )
        self.spectral = nn.Sequential(
            nn.Conv1d(4, 16, 5, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 24, 5, padding=2),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.05)
        )

    def forward(self, scalars, spectra):
        sc = self.scalar(scalars)
        if not torch.any(spectra):
            # Bulk-only rows have identical zero spectral inputs. Evaluate the
            # same per-row convolution once; expansion preserves summed gradients.
            sp = self.spectral(spectra[:1]).expand(len(scalars), -1, -1)
        else:
            sp = self.spectral(spectra)
        return self.fusion(torch.cat((sc, sp.mean(-1), sp.amax(-1)), dim=-1))


def tensors(design, backend, ntrain, mode):
    rows = np.r_[
        np.flatnonzero(design["split"] == 0)[:ntrain],
        np.flatnonzero(design["split"] == 1),
        np.flatnonzero(design["split"] == 2),
    ]
    sc = design["scalars"][rows]
    depth = (
        design["analytic"][rows]
        if backend == "analytic"
        else (
            np.load(ROOT / "data/prt_spectra.npz")["noiseless"][rows]
            + design["spectral_noise"][rows]
        )
    )
    if not np.isfinite(depth).all():
        raise ValueError("Dataset has nonfinite spectral rows")
    mean_s, std_s = sc[:ntrain].mean(0), sc[:ntrain].std(0)
    std_s = np.where(std_s > 1e-7, std_s, 1.0)
    mean_d, std_d = depth[:ntrain].mean(0), depth[:ntrain].std(0)
    spectral = np.stack(
        (
            (depth - mean_d) / std_d,
            np.zeros_like(depth),
            np.ones_like(depth),
            np.broadcast_to(
                (np.log(WAVE) - np.log(WAVE).mean()) / np.log(WAVE).std(), depth.shape
            ),
        ),
        axis=1,
    )
    if mode == "bulk":
        spectral[:] = 0
    target = logit(design["unit"][rows, 1:])
    mean_t, std_t = target[:ntrain].mean(0), target[:ntrain].std(0)
    stats = dict(
        scalar_mean=mean_s.tolist(),
        scalar_scale=std_s.tolist(),
        depth_mean=mean_d.tolist(),
        depth_scale=std_d.tolist(),
        target_mean=mean_t.tolist(),
        target_scale=std_t.tolist(),
    )
    arrays = [(sc - mean_s) / std_s, spectral, (target - mean_t) / std_t]
    return rows, [torch.tensor(a, dtype=torch.float32) for a in arrays], stats


def physical_summary(unit_targets):
    u = np.concatenate(
        (np.full((*unit_targets.shape[:-1], 1), 0.5), unit_targets), axis=-1
    )
    p = decode(u.reshape(-1, 13))
    v = np.column_stack(
        (
            p["interior"],
            p["atmosphere"],
            p["teq"],
            p["age"],
            p["kappa"],
            p["gamma"],
            p["cloud"],
        )
    )
    return v.reshape(*unit_targets.shape[:-1], 14)


def diagnostics(samples, truth, seed):
    from scipy.stats import kstest

    rng = np.random.default_rng(seed)
    n, s, d = samples.shape
    ranks = (np.sum(samples < truth[:, None], axis=1) + rng.uniform(size=(n, d))) / (
        s + 1
    )
    ks = [kstest(ranks[:, j], "uniform") for j in range(d)]
    levels = [0.5, 0.68, 0.9, 0.95]
    coverage = {}
    for level in levels:
        bounds = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=1)
        coverage[str(level)] = np.mean(
            (truth >= bounds[0]) & (truth <= bounds[1]), axis=0
        ).tolist()
    # Joint random-point distance ranks in prior-unit coordinates. Repeated
    # independent references diagnose sensitivity to choice of random point.
    tarp = []
    for _ in range(8):
        reference = rng.uniform(size=(n, d))
        dist_truth = np.linalg.norm(truth - reference, axis=1)
        dist_samples = np.linalg.norm(samples - reference[:, None], axis=2)
        fractions = (
            np.sum(dist_samples < dist_truth[:, None], axis=1) + rng.uniform(size=n)
        ) / (s + 1)
        check = kstest(fractions, "uniform")
        tarp.append(dict(statistic=float(check.statistic), pvalue=float(check.pvalue)))
    # Family-wise DKW threshold handles all marginal checks within one fitted model.
    bound = float(np.sqrt(np.log(2 * d / 0.05) / (2 * n)))
    deviations = [float(k.statistic) for k in ks]
    max_coverage = max(
        abs(np.array(coverage[str(level)]) - level).max() for level in levels
    )
    return dict(
        n_cases=n,
        n_draws=s,
        dimensions=d,
        coverage=coverage,
        sbc_ks_deviation=deviations,
        sbc_pvalues=[float(k.pvalue) for k in ks],
        simultaneous_dkw_95=bound,
        sbc_exceeds_simultaneous_band=[x > bound for x in deviations],
        maximum_coverage_error=float(max_coverage),
        tarp_random_point_checks=tarp,
        calibration_pass=bool(
            max(deviations) <= bound
            and max_coverage <= 0.05
            and min(x["pvalue"] for x in tarp) >= 0.05 / 8
        ),
    ), ranks


def train(backend, kind, mode, seed, ntrain, epochs=120, draws=512):
    import copy

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    name = f"{backend}_{kind}_{mode}_n{ntrain}_seed{seed}"
    directory = ROOT / "runs" / name
    directory.mkdir(exist_ok=True)
    if (directory / "metrics.json").exists():
        print("Completed run reused:", name, flush=True)
        return
    start = time.perf_counter()
    design = np.load(ROOT / "data/design.npz")
    rows, data, stats = tensors(design, backend, ntrain, mode)
    scalar, spectra, target = data
    model = Posterior(12, kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    best, best_epoch, best_state, wait = np.inf, 0, None, 0
    history = []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(ntrain, generator=gen)
        total = 0.0
        for idx in order.split(256):
            optimizer.zero_grad()
            loss = (
                -model.distribution(scalar[idx], spectra[idx])
                .log_prob(target[idx])
                .mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {name} at {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            val = np.mean(
                [
                    float(
                        -model.distribution(scalar[idx], spectra[idx])
                        .log_prob(target[idx])
                        .mean()
                    )
                    for idx in torch.arange(ntrain, ntrain + 3000).split(500)
                ]
            )
        history.append(
            dict(epoch=epoch + 1, train_nll=total / ntrain, validation_nll=float(val))
        )
        print(name, json.dumps(history[-1]), flush=True)
        if val < best - 1e-5:
            best, best_epoch, best_state, wait = (
                val,
                epoch + 1,
                copy.deepcopy(model.state_dict()),
                0,
            )
        else:
            wait += 1
        schedule.step()
        if wait >= 18:
            break
    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        dict(
            state_dict=best_state,
            stats=stats,
            kind=kind,
            dimensions=12,
            seed=seed,
            ntrain=ntrain,
            mode=mode,
            backend=backend,
            design_sha256=sha256_file(ROOT / "data/design.npz"),
        ),
        directory / "best_model.pt",
    )
    write_json_atomic(
        dict(history=history, best_epoch=best_epoch), directory / "history.json"
    )
    sample_chunks = []
    nll = []
    torch.manual_seed(seed + 100000)
    with torch.no_grad():
        for idx in torch.arange(ntrain + 3000, len(rows)).split(64):
            distribution = model.distribution(scalar[idx], spectra[idx])
            nll.extend((-distribution.log_prob(target[idx])).tolist())
            s = distribution.sample((draws,)).transpose(0, 1).numpy()
            sample_chunks.append(
                expit(
                    s * np.array(stats["target_scale"]) + np.array(stats["target_mean"])
                )
            )
    samples = np.concatenate(sample_chunks)
    test_rows = rows[ntrain + 3000 :]
    truth = design["unit"][test_rows, 1:]
    metrics, ranks = diagnostics(samples, truth, seed + 200000)
    phys = physical_summary(samples)
    phys_truth = physical_summary(truth)
    prior_phys = physical_summary(design["unit"][rows[:ntrain], 1:])
    mae = np.mean(np.abs(np.median(phys, axis=1) - phys_truth), axis=0)
    prior_mae = np.mean(np.abs(np.median(prior_phys, axis=0) - phys_truth), axis=0)
    metrics.update(
        name=name,
        backend=backend,
        kind=kind,
        mode=mode,
        seed=seed,
        ntrain=ntrain,
        epochs=len(history),
        best_epoch=best_epoch,
        best_validation_nll=float(best),
        test_nll=float(np.mean(nll)),
        seconds=time.perf_counter() - start,
        target_names=list(TARGET_NAMES),
        physical_mae=mae.tolist(),
        physical_prior_mae=prior_mae.tolist(),
        physical_mae_gain=(1 - mae / prior_mae).tolist(),
        physical_contraction=(
            1 - np.median(phys.std(1), axis=0) / prior_phys.std(0)
        ).tolist(),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    np.savez_compressed(
        directory / "posterior_samples.npz",
        sample_unit=samples.astype(np.float32),
        truth_unit=truth,
        test_rows=test_rows,
        ranks=ranks,
        physical_truth=phys_truth,
    )
    write_json_atomic(metrics, directory / "metrics.json")
    print("FINISHED", name, json.dumps(metrics), flush=True)


def reference(case, seed=1101, nlive=400):
    import dynesty
    from dynesty.utils import resample_equal

    design = np.load(ROOT / "data/design.npz")
    index = int(np.flatnonzero(design["split"] == 2)[case])
    obs = np.r_[design["scalars"][index, :2], design["analytic"][index]]
    wave = np.geomspace(0.6, 5.3, 1000)
    response = bin_response_matrix(wave, EDGES[:-1], EDGES[1:])
    directory = ROOT / "runs" / f"reference_case{case}_seed{seed}"
    directory.mkdir(exist_ok=True)
    if (directory / "metrics.json").exists():
        return
    start = time.perf_counter()

    def likelihood(u):
        return log_likelihood(u, obs, wave, response, SIGMA)

    sampler = dynesty.NestedSampler(
        likelihood,
        lambda u: u,
        13,
        nlive=nlive,
        sample="rslice",
        bound="multi",
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(dlogz=0.15, print_progress=False)
    result = sampler.results
    weights = np.exp(result.logwt - result.logz[-1])
    equal = resample_equal(result.samples, weights, rstate=np.random.default_rng(seed))
    np.savez_compressed(
        directory / "posterior.npz",
        unit=equal,
        weighted_unit=result.samples,
        weights=weights,
        truth=design["unit"][index],
        logl=result.logl,
    )
    write_json_atomic(
        dict(
            case=case,
            test_row=index,
            seed=seed,
            nlive=nlive,
            ncall=int(np.sum(result.ncall)),
            logz=float(result.logz[-1]),
            logzerr=float(result.logzerr[-1]),
            effective_samples=float(1 / np.sum(weights**2)),
            seconds=time.perf_counter() - start,
            contract=(
                "All 13 coordinates integrated; identical selected prior "
                "and candidate-dependent Gaussian scales"
            ),
            caveat=(
                "Rejected radius prior is represented by zero likelihood "
                "outside acceptance. Evidence needs the selection constant; "
                "the posterior is normalized correctly."
            ),
        ),
        directory / "metrics.json",
    )
    print("REFERENCE FINISHED", case, seed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "prt", "train", "reference"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--backend", default="analytic")
    parser.add_argument("--kind", default="mdn")
    parser.add_argument("--mode", default="joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ntrain", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--case", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "prt":
        generate_prt(args.workers, args.limit)
    elif args.command == "train":
        train(args.backend, args.kind, args.mode, args.seed, args.ntrain, args.epochs)
    else:
        reference(args.case, args.seed)


if __name__ == "__main__":
    main()
