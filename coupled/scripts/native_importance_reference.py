"""Native-likelihood importance follow-up for fixed controlled cases."""

# ruff: noqa: E402, E501
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import time

import numpy as np
import rescue_analysis as analysis
import rescue_training as train
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit, logit, logsumexp

from coupled_retrieval.data.rescue_model import sample_grid_density
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT, study = train.ROOT, train.study


def grid_density(axes, log_density):
    rho = np.exp(log_density - np.max(log_density))
    integral = rho.copy()
    for dimension in reversed(range(len(axes))):
        integral = np.trapezoid(integral, x=axes[dimension], axis=dimension)
    return RegularGridInterpolator(axes, rho / float(integral), bounds_error=True)


def weighted_summary(unit, weight):
    w = np.asarray(weight) / np.sum(weight)
    mean = np.sum(w[:, None] * unit, axis=0)
    quantiles = []
    for j in range(unit.shape[1]):
        order = np.argsort(unit[:, j])
        cdf = np.cumsum(w[order]) - 0.5 * w[order]
        quantiles.append(np.interp([0.05, 0.5, 0.95], cdf, unit[order, j]))
    return dict(
        ess=float(1 / np.sum(w * w)),
        maximum_normalized_weight=float(w.max()),
        mean_unit=mean.tolist(),
        mean_mcse_unit=np.sqrt(
            np.sum(w[:, None] ** 2 * (unit - mean) ** 2, axis=0)
        ).tolist(),
        quantiles_unit=np.array(quantiles).T.tolist(),
    )


def proposal(problem, case, repeat, n=1024):
    dimension = int(problem[-1])
    encoder = json.loads((ROOT / "evidence" / f"selection_{problem}.json").read_text())[
        "selected_encoder"
    ]
    sc, depth, truth, _, rows = train.arrays(problem, final=True)
    folder = ROOT / "runs" / f"reference_{problem}_case{case}"
    reference = np.load(folder / "posterior.npz")
    axes = [reference[f"axis{j}"] for j in range(dimension)]
    grid_pdf = grid_density(axes, reference["loglike"])
    rng = np.random.default_rng(720000 + 1000 * dimension + 10 * case + repeat)
    number_nn = rng.binomial(n, 0.8)
    which = rng.integers(0, 3, size=number_nn)
    distributions, stats, pieces = [], [], []
    with torch.no_grad():
        for member, seed in enumerate((42, 43, 44)):
            model, saved = train.load_model(
                ROOT / "runs" / f"{problem}_{encoder}_joint_seed{seed}"
            )
            x, _ = train.transform(
                sc[case : case + 1],
                depth[case : case + 1],
                truth[case : case + 1],
                saved["stats"],
                encoder,
            )
            distribution = model.distribution(x)
            distributions.append(distribution)
            stats.append(saved["stats"])
            count = int(np.sum(which == member))
            torch.manual_seed(
                730000 + 1000 * dimension + 100 * case + 10 * repeat + member
            )
            z = distribution.sample((count,))[:, 0].numpy().astype(float)
            pieces.append(
                expit(
                    z * np.array(saved["stats"]["target_scale"])
                    + np.array(saved["stats"]["target_mean"])
                )
            )
        pieces.append(
            sample_grid_density(
                axes,
                reference["loglike"],
                n - number_nn,
                740000 + 1000 * dimension + 10 * case + repeat,
            )
        )
        unit = np.concatenate(pieces)[rng.permutation(n)]
        if np.any((unit <= 0) | (unit >= 1)):
            raise RuntimeError(
                "Proposal reached a floating-point endpoint; do not silently clip"
            )
        logq_members = []
        for dist, s in zip(distributions, stats, strict=True):
            z = (logit(unit) - s["target_mean"]) / s["target_scale"]
            lp = dist.log_prob(
                torch.tensor(z[:, None, :], dtype=torch.float32)
            ).numpy()[:, 0]
            jac = np.sum(
                np.log(s["target_scale"]) + np.log(unit) + np.log1p(-unit), axis=1
            )
            logq_members.append(lp - jac)
        logq_nn = logsumexp(logq_members, axis=0) - np.log(3)
        with np.errstate(divide="ignore"):
            logq_grid = np.log(grid_pdf(unit))
        logq = np.logaddexp(np.log(0.8) + logq_nn, np.log(0.2) + logq_grid)
    if not np.isfinite(logq).all():
        raise RuntimeError("Nonfinite mixture proposal density")
    name = f"{problem}_case{case}_repeat{repeat}"
    np.savez_compressed(
        ROOT / "data" / f"importance_proposals_{name}.npz",
        unit=unit,
        logq=logq,
        observed=depth[case],
        truth=truth[case],
        final_row=rows[case],
    )
    return name, unit


def native_chunk(job):
    name, start, unit = job
    folder = ROOT / "data/native_importance_chunks"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}_{start:06d}.npz"
    digest = __import__("hashlib").sha256(np.asarray(unit).tobytes()).hexdigest()
    if path.exists() and path.with_suffix(".json").exists():
        record = json.loads(path.with_suffix(".json").read_text())
        if record["input_digest"] == digest and not record["failures"]:
            return name, start, len(unit)
    physics = study.controlled_physics(unit)
    spectra = np.full((len(unit), 100), np.nan)
    failures = []
    for row in range(len(unit)):
        try:
            spectra[row] = study.native_spectrum(physics, row)[0]
        except Exception as error:
            failures.append(dict(row=start + row, error=repr(error)))
    np.savez_compressed(path, depth=spectra)
    write_json_atomic(
        dict(
            name=name,
            start=start,
            rows=len(unit),
            input_digest=digest,
            failures=failures,
        ),
        path.with_suffix(".json"),
    )
    if failures:
        raise RuntimeError(f"Native failures retained in {path}")
    return name, start, len(unit)


def finish():
    records = []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes_plot = plt.subplots(4, 3, figsize=(15, 12))
    for position, (dimension, case) in enumerate([(2, 0), (3, 0), (3, 1), (3, 2)]):
        problem = f"control{dimension}"
        neural = np.load(
            ROOT / "runs" / f"{problem}_flat_joint_ensemble/posterior.npz"
        )["sample_unit"][case]
        reference = np.load(
            ROOT / "runs" / f"reference_{problem}_case{case}/posterior.npz"
        )["fine"]
        summaries = []
        all_unit = []
        all_logw = []
        for repeat in range(2):
            name = f"{problem}_case{case}_repeat{repeat}"
            data = np.load(ROOT / "data" / f"importance_proposals_{name}.npz")
            unit, logq = data["unit"], data["logq"]
            files = sorted(
                (ROOT / "data/native_importance_chunks").glob(f"{name}_*.npz")
            )
            predicted = np.concatenate([np.load(p)["depth"] for p in files])
            if predicted.shape != (1024, 100) or not np.isfinite(predicted).all():
                raise RuntimeError("Incomplete native importance reference")
            logw = (
                -0.5
                * np.sum(
                    ((predicted - data["observed"]) / study.base.SIGMA) ** 2, axis=1
                )
                - logq
            )
            logw[np.any((unit < 1e-7) | (unit > 1 - 1e-7), axis=1)] = -np.inf
            weight = np.exp(logw - logsumexp(logw))
            summary = weighted_summary(unit, weight)
            summaries.append(summary)
            np.savez_compressed(
                ROOT / "data" / f"importance_reference_{name}.npz",
                unit=unit,
                weight=weight,
                log_weight=logw,
                depth=predicted,
            )
            all_unit.append(unit)
            all_logw.append(logw)
            physical = analysis.physical_values(problem, unit)
            for j in range(dimension):
                axes_plot[position, j].hist(
                    physical[:, j],
                    bins=np.linspace(*[(-6, -2), (400, 900), (-4, 0)][j], 51),
                    weights=weight,
                    density=True,
                    histtype="step",
                    color=["#1E3A5F", "#B45309"][repeat],
                    label=f"Native IS repeat {repeat + 1}",
                    lw=1.5,
                )
        unit = np.concatenate(all_unit)
        logw = np.concatenate(all_logw)
        weights = np.exp(logw - logsumexp(logw))
        combined = weighted_summary(unit, weights)
        repeat_delta = float(
            np.max(
                abs(
                    np.array(summaries[0]["quantiles_unit"])
                    - np.array(summaries[1]["quantiles_unit"])
                )
            )
        )
        record = dict(
            problem=problem,
            case=case,
            proposals_per_repeat=1024,
            repeats=summaries,
            combined=combined,
            repeat_maximum_quantile_shift_unit=repeat_delta,
            grid_maximum_quantile_shift_unit=float(
                np.max(
                    abs(
                        np.quantile(reference, [0.05, 0.5, 0.95], axis=0)
                        - np.array(combined["quantiles_unit"])
                    )
                )
            ),
            neural_maximum_quantile_shift_unit=float(
                np.max(
                    abs(
                        np.quantile(neural, [0.05, 0.5, 0.95], axis=0)
                        - np.array(combined["quantiles_unit"])
                    )
                )
            ),
            stability_rule_met=bool(
                min(s["ess"] for s in summaries) >= 256
                and max(s["maximum_normalized_weight"] for s in summaries) <= 0.02
                and repeat_delta <= 0.02
            ),
        )
        records.append(record)
        neural_physical = analysis.physical_values(problem, neural)
        truth = analysis.physical_values(problem, data["truth"][None])[0]
        for j in range(3):
            ax = axes_plot[position, j]
            if j >= dimension:
                ax.axis("off")
                continue
            ax.hist(
                neural_physical[:, j],
                bins=np.linspace(*[(-6, -2), (400, 900), (-4, 0)][j], 51),
                density=True,
                histtype="step",
                color="#087F8C",
                label="Frozen neural mixture",
                lw=1.5,
            )
            ax.axvline(truth[j], ls="--", color="#475569", label="Simulated truth")
            ax.set(
                xlabel=[
                    "log10 H2O VMR",
                    "Equilibrium temperature (K)",
                    "log10 cloud pressure (bar)",
                ][j],
                ylabel="Marginal density",
                title=f"{dimension}D case {case}; ESS {summaries[0]['ess']:.0f}/{summaries[1]['ess']:.0f}",
            )
            if position == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.suptitle(
        "Native-likelihood importance follow-up: two independent 1,024-proposal runs per fixed case\nProposal = 80% frozen neural mixture + 20% finite-grid density; no model retraining",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROOT / "Importance_Reference_Checks.pdf")
    fig.savefig(ROOT / "preview/importance_reference_checks.png", dpi=180)
    plt.close(fig)
    freeze = json.loads((ROOT / "evidence/frozen_before_final_tests.json").read_text())
    for name, digest in freeze["checkpoints"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError("A frozen checkpoint changed")
    write_json_atomic(
        dict(
            records=records,
            native_rows=8192,
            model_checkpoints_unchanged=True,
            scope="Post-grid-resolution numerical-reference follow-up, known-by-design control nuisances only. Raw importance ESS and repeat agreement do not certify missing-mode coverage or exact physical truth. Primary model choices, gates, scores and failed grids remain unchanged.",
        ),
        ROOT / "evidence/importance_reference_checks.json",
    )
    lines = [
        "# Native importance-reference follow-up",
        "",
        "Primary models and calibration scores are unchanged. The failed 3D grids remain recorded.",
        "",
        "| Control | Fixed case | ESS repeat 1 / 2 | Largest repeat quantile shift (unit) | Stability rule | Neural / native quantile shift | Grid / native quantile shift |",
        "|---|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r['problem']} | {r['case']} | {r['repeats'][0]['ess']:.0f} / {r['repeats'][1]['ess']:.0f} | {r['repeat_maximum_quantile_shift_unit']:.4f} | {'met' if r['stability_rule_met'] else 'not met'} | {r['neural_maximum_quantile_shift_unit']:.4f} | {r['grid_maximum_quantile_shift_unit']:.4f} |"
        )
    lines += [
        "",
        "Every proposal is checked with native pRT. The finite grid appears only in the proposal density; the weights correct it using the native likelihood. Known control nuisances are fixed by design. This is not a full-model nuisance-marginal reference. Stability checks are finite-sample diagnostics, not proof against missed modes. Read IMPORTANCE_REFERENCE_PLAN.md and the raw weights, proposals and native spectra.",
    ]
    (ROOT / "IMPORTANCE_REFERENCE_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(records, indent=2), flush=True)


def main():
    if train.DEVICE.type != "cpu":
        raise RuntimeError("Use CPU for this reference follow-up")
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:10]))
    jobs = []
    for dimension, case in [(2, 0), (3, 0), (3, 1), (3, 2)]:
        for repeat in range(2):
            name, unit = proposal(f"control{dimension}", case, repeat)
            jobs += [
                (name, start, unit[start : start + 100])
                for start in range(0, len(unit), 100)
            ]
    while not (ROOT / "evidence/native_posterior_predictive.json").exists():
        time.sleep(5)
    study.configure_native()
    done = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=8,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=study.init_native,
    ) as pool:
        for future in concurrent.futures.as_completed(
            [pool.submit(native_chunk, job) for job in jobs]
        ):
            name, start, count = future.result()
            done += count
            write_json_atomic(
                dict(status="running", native_completed=done, native_total=8192),
                ROOT / "evidence/importance_reference_status.json",
            )
            print("NATIVE_IMPORTANCE", name, start, count, "total", done, flush=True)
    finish()
    write_json_atomic(
        dict(status="complete", native_completed=8192, native_total=8192),
        ROOT / "evidence/importance_reference_status.json",
    )


if __name__ == "__main__":
    main()
