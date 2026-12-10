"""Physical audits and fresh-test diagnostics for the deadline follow-up."""

# ruff: noqa: E402, E501
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing

import numpy as np
import rescue_training as train
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from coupled_retrieval.data.rescue_model import (
    hydrostatic_reanchor,
    sample_grid_density,
)
from coupled_retrieval.reproducibility import write_json_atomic

study, ROOT, OLD = train.study, train.ROOT, train.OLD


def physics_audit():
    """Diagnose the forward model, using no neural-test outcome."""
    study.configure_native()
    study.init_native()
    from petitRADTRANS.radtrans import Radtrans

    sensitivity = {}
    for dim in (0, 1, 2):
        u = np.full((9, 3), 0.5)
        u[:, dim] = np.linspace(0, 1, 9)
        physics = study.controlled_physics(u)
        spectra = np.stack(
            [study.native_spectrum(physics, i)[0] for i in range(len(u))]
        )
        sensitivity[f"parameter{dim}"] = spectra
        sensitivity[f"unit{dim}"] = u[:, dim]
    np.savez_compressed(
        ROOT / "data/sensitivity.npz",
        wavelength=study.base.WAVE,
        sigma=study.base.SIGMA,
        **sensitivity,
    )
    reference = study.accepted_prior(3, 2026102755)
    columns = [1, 2, 3, 9]
    jacobian_records = []
    for case, u in enumerate(reference):
        p = study.decode(u)
        spectra, _ = study.native_spectrum(p)
        scale = np.r_[0.05 * p["mass"][0], 0.02 * p["radius"][0], study.base.SIGMA]
        for step in (1e-3, 1e-4):
            jacobian = []
            for column in columns:
                plus, minus = u.copy(), u.copy()
                plus[column] += step
                minus[column] -= step
                pp, pm = study.decode(plus), study.decode(minus)
                fp, fm = study.native_spectrum(pp)[0], study.native_spectrum(pm)[0]
                op = np.r_[pp["mass"][0], pp["radius"][0], fp]
                om = np.r_[pm["mass"][0], pm["radius"][0], fm]
                jacobian.append((op - om) / (2 * step) / scale)
            matrix = np.stack(jacobian, axis=1)
            singular = np.linalg.svd(matrix, compute_uv=False)
            jacobian_records.append(
                dict(
                    case=case,
                    step=step,
                    singular_values=singular.tolist(),
                    relative_singular_values=(singular / singular[0]).tolist(),
                    relative_rank_one_residual=float(
                        np.linalg.norm(singular[1:]) / np.linalg.norm(singular)
                    ),
                )
            )
    boundary = []
    for case, u in enumerate((np.array([0.3, 0.4]), np.array([0.7, 0.8]))):
        p = study.controlled_physics(u)
        original, tp = study.native_spectrum(p)
        radius = p["radius"][0] * study.R_EARTH
        shifted_radius = hydrostatic_reanchor(
            radius, p["mass"][0], study.PRESSURE, tp, p["mu"][0], 1.0
        )
        shifted, _ = study.native_spectrum(
            p, reference_pressure=1.0, reference_radius=shifted_radius, temperatures=tp
        )
        grid_radius = Radtrans._compute_radius_hydrostatic_equilibrium(
            study.PRESSURE,
            tp,
            np.full(100, p["mu"][0]),
            p["gravity"][0],
            10.0,
            radius,
            True,
        )
        numerical_radius = float(np.interp(0.0, np.log(study.PRESSURE), grid_radius))
        native_shifted, _ = study.native_spectrum(
            p,
            reference_pressure=1.0,
            reference_radius=numerical_radius,
            temperatures=tp,
        )
        boundary.append(
            dict(
                case=case,
                radius_10bar_earth=float(radius / study.R_EARTH),
                analytic_radius_1bar_earth=float(shifted_radius / study.R_EARTH),
                native_radius_1bar_earth=float(numerical_radius / study.R_EARTH),
                analytic_reanchor_maximum_depth_change_ppm=float(
                    abs(shifted - original).max()
                ),
                native_reanchor_maximum_depth_change_ppm=float(
                    abs(native_shifted - original).max()
                ),
                mean_molar_mass=float(p["mu"][0]),
                minimum_temperature=float(tp.min()),
                maximum_temperature=float(tp.max()),
            )
        )
    old = np.load(OLD / "data/design.npz")
    depth = np.load(OLD / "data/prt_spectra.npz")["noiseless"]
    r10 = study.decode(old["unit"])["radius"]
    rband = study.passband_radius(depth, study.base.EDGES)
    write_json_atomic(
        dict(
            interior_columns=[
                "solid iron stick",
                "solid rock stick",
                "log envelope fraction",
                "age",
            ],
            structural_result="All four interior/age coordinates enter the current observation map only through R10. Their observation Jacobian has rank at most one, leaving three local null directions. This does not imply that the prior-conditioned water marginal cannot update.",
            native_jacobian=jacobian_records,
            boundary_reanchor=boundary,
            photometric_radius_fractional_offset_quantiles_10_50_90=np.quantile(
                rband / r10 - 1, [0.1, 0.5, 0.9]
            ).tolist(),
            coupling_change="full_band replaces the R10 scalar measurement by a separately noisy synthetic passband-radius observation calculated from the same physical spectrum. The surrogate interior law is not replaced by a physical EOS.",
            caveat="Boundary re-anchoring holds T(P) fixed and changes gravity consistently with the same mass. It is a numerical atmospheric boundary test, not interior EOS validation.",
        ),
        ROOT / "evidence/physics_audit.json",
    )
    print("PHYSICS_AUDIT_COMPLETE", flush=True)


def domain_audit():
    """Flag unsupported hydrostatic profiles without dropping any study case."""
    from petitRADTRANS.radtrans import Radtrans

    reports = []
    sources = [("original_full", OLD / "data/design.npz")]
    fresh = ROOT / "data/full_fresh.npz"
    if fresh.exists():
        sources.append(("fresh_full", fresh))
    for name in ("control2", "control3"):
        path = ROOT / "data" / f"{name}.npz"
        if path.exists():
            sources.append((name, path))
    for name, path in sources:
        unit = np.load(path)["unit"]
        p = (
            study.controlled_physics(unit)
            if name.startswith("control")
            else study.decode(unit)
        )
        invalid, cold, maximum = [], [], []
        for i in range(len(unit)):
            tp = study.compute_tp_profile(
                p["teq"][i],
                p["kappa"][i],
                p["gamma"][i],
                study.PRESSURE,
                p["gravity"][i],
            )
            radius = Radtrans._compute_radius_hydrostatic_equilibrium(
                study.PRESSURE,
                tp,
                np.full(100, p["mu"][i]),
                p["gravity"][i],
                10.0,
                p["radius"][i] * study.R_EARTH,
                True,
            )
            invalid.append(bool(np.any(~np.isfinite(radius)) or np.any(radius <= 0)))
            cold.append(bool(tp.min() < 200))
            maximum.append(float(np.max(radius) / study.R_EARTH))
        np.savez_compressed(
            ROOT / "data" / f"{name}_domain_flags.npz",
            hydrostatic_invalid=np.array(invalid),
            cold_cia=np.array(cold),
            maximum_atmospheric_radius_earth=np.array(maximum),
        )
        reports.append(
            dict(
                population=name,
                rows=len(unit),
                hydrostatic_invalid=int(sum(invalid)),
                cold_cia=int(sum(cold)),
                excluded_rows=0,
            )
        )
    write_json_atomic(
        dict(
            records=reports,
            interpretation="A finite pRT spectrum is not proof of a physically valid atmosphere. pRT's transmission calculation replaces negative hydrostatic radii internally. Flags describe the prior population; no case is removed to improve a score. A physically restricted prior would be a separate experiment with matching training and final populations.",
        ),
        ROOT / "evidence/domain_audit.json",
    )


def pair_classifier(samples, truth, observations):
    rng = np.random.default_rng(716)
    order = rng.permutation(len(truth))
    cut = int(0.7 * len(order))
    fitting, testing = order[:cut], order[cut:]
    real = np.column_stack((truth, observations))
    estimated = np.column_stack((samples[:, 0], observations))
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=10, n_jobs=1, random_state=716
    )
    model.fit(
        np.r_[real[fitting], estimated[fitting]],
        np.r_[np.zeros(len(fitting)), np.ones(len(fitting))],
    )
    accuracy_by_case = (
        (model.predict(real[testing]) == 0).astype(float)
        + (model.predict(estimated[testing]) == 1).astype(float)
    ) / 2
    accuracy = float(accuracy_by_case.mean())
    deviations = accuracy_by_case - 0.5
    permutations = (rng.choice([-1, 1], (9999, len(testing))) * deviations).mean(1)
    p = float((1 + np.sum(abs(permutations) >= abs(accuracy - 0.5))) / 10000)
    return dict(
        accuracy=accuracy,
        paired_permutation_pvalue=p,
        fitting_cases=len(fitting),
        testing_cases=len(testing),
        reject_familywise=p < 0.05 / 38,
        alpha_each=0.05 / 38,
        scope="Supplemental joint-pair check, not a local conditional classifier proof",
    )


def physical_values(problem, unit):
    if problem.startswith("control"):
        values = unit.copy()
        values[..., 0] = -6 + 4 * values[..., 0]
        values[..., 1] = 400 + 500 * values[..., 1]
        if unit.shape[-1] == 3:
            values[..., 2] = -4 + 4 * values[..., 2]
        return values
    return study.base.physical_summary(unit)


def supplement(directory):
    record = json.loads((directory / "metrics.json").read_text())
    problem = record["problem"]
    data = np.load(directory / "posterior.npz")
    samples = data["sample_unit"].astype(float)
    truth = data["truth_unit"]
    sc, depth, _, _, _ = train.arrays(problem, final=True)
    observation = (
        np.column_stack((sc[:, :2], depth)) if record["mode"] == "joint" else sc[:, :2]
    )
    joint = pair_classifier(samples, truth, observation)
    phys = physical_values(problem, samples)
    physical_truth = physical_values(problem, truth)
    _, _, training_unit, ntrain, _ = train.arrays(problem)
    prior = physical_values(problem, training_unit[:ntrain])
    if problem.startswith("control"):
        science = phys
        science_truth = physical_truth
        science_prior = prior
        names = ["log10 H2O VMR", "equilibrium temperature K"] + (
            ["log10 cloud bar"] if truth.shape[1] == 3 else []
        )
        physical_report = None
    else:
        science = np.stack((phys[..., 2], np.log10(phys[..., 5])), axis=-1)
        science_truth = np.stack(
            (physical_truth[..., 2], np.log10(physical_truth[..., 5])), axis=-1
        )
        science_prior = np.stack((prior[..., 2], np.log10(prior[..., 5])), axis=-1)
        names = ["interior water fraction", "log10 H2O VMR"]
        physical_report, _ = study.base.diagnostics(
            phys / np.array([1] * 9 + [1000, 9, 1, 20, 100]),
            physical_truth / np.array([1] * 9 + [1000, 9, 1, 20, 100]),
            300000 + record["seed"],
        )
        from coupled_retrieval.data.review_model import feasible_radius_support

        valid = feasible_radius_support(phys[:, ::32].reshape(-1, 14))
        record["radius_support_invalid_fraction"] = float(np.mean(~valid))
        record["radius_support_draws"] = len(valid)
        record["maximum_interior_closure_error"] = float(
            abs(phys[..., :4].sum(-1) - 1).max()
        )
        record["maximum_gas_closure_error"] = float(
            abs(phys[..., 4:9].sum(-1) - 1).max()
        )
    prediction = np.median(science, axis=1)
    error = abs(prediction - science_truth)
    prior_error = abs(np.median(science_prior, axis=0) - science_truth)
    width = np.quantile(science, [0.16, 0.84], axis=1)
    prior_width = np.diff(np.quantile(science_prior, [0.16, 0.84], axis=0), axis=0)[0]
    record.update(
        science_names=names,
        science_mae=error.mean(0).tolist(),
        science_prior_mae=prior_error.mean(0).tolist(),
        science_mae_gain=(1 - error.mean(0) / prior_error.mean(0)).tolist(),
        median_68_width=np.median(width[1] - width[0], axis=0).tolist(),
        median_68_contraction=(
            1 - np.median(width[1] - width[0], axis=0) / prior_width
        ).tolist(),
        joint_classifier=joint,
        physical_calibration_pass=physical_report["calibration_pass"]
        if physical_report
        else None,
    )
    subgroups = []
    grouping = sc[:, 1] if not problem.startswith("control") else depth.mean(1)
    edges = np.quantile(grouping, np.linspace(0, 1, 5))
    for j in range(4):
        selected = (grouping >= edges[j]) & (
            (grouping <= edges[j + 1]) if j == 3 else (grouping < edges[j + 1])
        )
        report, _ = study.base.diagnostics(
            samples[selected], truth[selected], 22000 + j
        )
        subgroups.append(
            dict(group=j + 1, observed_bounds=edges[j : j + 2].tolist(), **report)
        )
    np.savez_compressed(
        directory / "science_errors.npz",
        absolute_error=error,
        prediction=prediction,
        truth=science_truth,
    )
    write_json_atomic(
        dict(
            physical=physical_report,
            observed_subgroups=subgroups,
            grouping="observed radius"
            if not problem.startswith("control")
            else "observed mean depth",
        ),
        directory / "extra_calibration.json",
    )
    write_json_atomic(record, directory / "metrics.json")
    return record


def ensemble(problem, encoder, mode):
    directories = [
        ROOT / "runs" / train.run_name(problem, encoder, mode, seed)
        for seed in (42, 43, 44)
    ]
    data = [np.load(d / "posterior.npz") for d in directories]
    samples = np.stack([d["sample_unit"] for d in data])
    n, draws = samples.shape[1:3]
    rng = np.random.default_rng(90551)
    which = rng.integers(0, 3, size=(n, draws))
    combined = samples[which, np.arange(n)[:, None], np.arange(draws)[None, :]]
    report, ranks = study.base.diagnostics(combined, data[0]["truth_unit"], 90552)
    lp = logsumexp(np.stack([d["log_prob_unit"] for d in data]), axis=0) - np.log(3)
    name = f"{problem}_{encoder}_{mode}_ensemble"
    directory = ROOT / "runs" / name
    directory.mkdir(exist_ok=True)
    np.savez_compressed(
        directory / "posterior.npz",
        sample_unit=combined,
        truth_unit=data[0]["truth_unit"],
        final_rows=data[0]["final_rows"],
        ranks=ranks,
        log_prob_unit=lp,
    )
    report.update(
        name=name,
        problem=problem,
        encoder=encoder,
        mode=mode,
        seed=90552,
        test_nll_unit=float(-lp.mean()),
        ensemble_members=[d.name for d in directories],
        scope="Predeclared equal mixture of every seed, not a selected successful seed",
    )
    write_json_atomic(report, directory / "metrics.json")
    return directory


def all_models():
    if not (ROOT / "evidence/frozen_before_final_tests.json").exists():
        raise RuntimeError("Final evaluation freeze is missing")
    original = list((ROOT / "runs").glob("*_seed*/metrics.json"))
    if len(original) != 33:
        raise RuntimeError(f"Require 33 fitted final results, got {len(original)}")
    for problem in ("control2", "control3", "full_r10"):
        encoder = json.loads(
            (ROOT / "evidence" / f"selection_{problem}.json").read_text()
        )["selected_encoder"]
        ensemble(problem, encoder, "joint")
    encoder = json.loads((ROOT / "evidence/selection_full_band.json").read_text())[
        "selected_encoder"
    ]
    for mode in ("bulk", "joint"):
        ensemble("full_band", encoder, mode)
    records = []
    for directory in sorted((ROOT / "runs").glob("*")):
        if not (directory / "metrics.json").exists():
            continue
        records.append(supplement(directory))
        print("SUPPLEMENTED", directory.name, flush=True)
    paired = []
    rng = np.random.default_rng(1871)
    for suffix in [f"seed{s}" for s in (42, 43, 44)] + ["ensemble"]:
        paths = [
            ROOT / "runs" / f"full_band_{encoder}_{mode}_{suffix}/science_errors.npz"
            for mode in ("bulk", "joint")
        ]
        difference = (
            np.load(paths[0])["absolute_error"] - np.load(paths[1])["absolute_error"]
        )
        boot = np.stack(
            [
                difference[rng.integers(len(difference), size=len(difference))].mean(0)
                for _ in range(1000)
            ]
        )
        paired.append(
            dict(
                fit=suffix,
                bulk_minus_joint_mae=difference.mean(0).tolist(),
                paired_bootstrap_95=np.quantile(boot, [0.025, 0.975], axis=0).tolist(),
            )
        )
    write_json_atomic(
        dict(
            records=records,
            paired_band_comparisons=paired,
            caveat="Shared test cases and initialization seeds do not constitute independent training-population repeats",
        ),
        ROOT / "evidence/final_results.json",
    )


def prior_baselines():
    reports = []
    for problem in ("control2", "control3", "full_r10"):
        _, _, truth, _, _ = train.arrays(problem, final=True)
        n, d = truth.shape
        rng = np.random.default_rng(83622)
        if problem.startswith("control"):
            samples = rng.uniform(1e-7, 1 - 1e-7, (n, 512, d))
        else:
            chunks = []
            for start in range(0, n, 32):
                count = min(32, n - start)
                chunks.append(
                    study.accepted_prior(count * 512, 83622 + start)[:, 1:].reshape(
                        count, 512, d
                    )
                )
            samples = np.concatenate(chunks)
        report, ranks = study.base.diagnostics(samples, truth, 83623)
        report.update(
            problem=problem,
            interpretation="Observation-independent exact prior sampler. Calibration alone does not establish useful information. This original full-R10 prior baseline does not apply to the corrected compact full-band prior.",
        )
        reports.append(report)
        np.savez_compressed(ROOT / "data" / f"prior_{problem}_ranks.npz", ranks=ranks)
    write_json_atomic(dict(records=reports), ROOT / "evidence/prior_baselines.json")


def compare_samples(a, b, seed=42):
    rng = np.random.default_rng(seed)
    n = min(1000, len(a), len(b))
    a, b = (
        a[rng.choice(len(a), n, replace=False)],
        b[rng.choice(len(b), n, replace=False)],
    )
    x, y = np.r_[a, b], np.r_[np.zeros(n), np.ones(n)]
    estimator = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=12, n_jobs=1, random_state=seed
    )
    scores = cross_val_score(
        estimator, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed)
    )
    return dict(
        c2st=float(scores.mean()),
        fold_std=float(scores.std()),
        energy=float(2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean()),
        n_each=n,
    )


def references():
    records = []
    for dim in (2, 3):
        problem = f"control{dim}"
        data = np.load(ROOT / "data" / f"{problem}.npz")
        grid = np.load(ROOT / "data" / f"grid{dim}.npz")
        axes = [grid[f"axis{j}"] for j in range(dim)]
        shape = tuple(len(a) for a in axes)
        depth = grid["depth"].reshape(*shape, 100)
        selected = json.loads(
            (ROOT / "evidence" / f"selection_{problem}.json").read_text()
        )["selected_encoder"]
        posterior = np.load(
            ROOT / "runs" / f"{problem}_{selected}_joint_ensemble/posterior.npz"
        )
        for case, row in enumerate(np.flatnonzero(data["split"] == 3)[:3]):
            loglike = -0.5 * np.sum(
                ((depth - data["observed"][row]) / study.base.SIGMA) ** 2, axis=-1
            )
            fine = sample_grid_density(axes, loglike, 8192, 11000 + dim * 100 + case)
            repeat = sample_grid_density(axes, loglike, 8192, 21000 + dim * 100 + case)
            coarse = sample_grid_density(
                [a[::2] for a in axes],
                loglike[tuple(slice(None, None, 2) for _ in axes)],
                8192,
                31000 + dim * 100 + case,
            )
            comparison = compare_samples(fine, coarse)
            quantile_error = float(
                abs(
                    np.quantile(fine, [0.05, 0.5, 0.95], axis=0)
                    - np.quantile(coarse, [0.05, 0.5, 0.95], axis=0)
                ).max()
            )
            record = dict(
                problem=problem,
                case=case,
                final_row=int(row),
                grid_shape=list(shape),
                resolution_comparison=comparison,
                reference_repeat=compare_samples(fine, repeat),
                grid_maximum_quantile_change=quantile_error,
                grid_resolution_pass=bool(
                    comparison["c2st"] <= 0.55 and quantile_error <= 0.02
                ),
                network_vs_grid=compare_samples(posterior["sample_unit"][case], fine),
                caveat="Finite native-grid quadrature, resolution tested, known-by-design control nuisances only",
            )
            folder = ROOT / "runs" / f"reference_{problem}_case{case}"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(
                folder / "posterior.npz",
                fine=fine,
                repeat=repeat,
                coarse=coarse,
                truth=data["unit"][row],
                loglike=loglike,
                **{f"axis{j}": a for j, a in enumerate(axes)},
            )
            write_json_atomic(record, folder / "reference_metrics.json")
            records.append(record)
    write_json_atomic(dict(records=records), ROOT / "evidence/reference_checks.json")


def predictive(workers=8):
    """Native pRT PPC for control ensembles, with every unknown sampled."""
    study.configure_native()
    jobs, information = [], []
    for dim in (2, 3):
        problem = f"control{dim}"
        selected = json.loads(
            (ROOT / "evidence" / f"selection_{problem}.json").read_text()
        )["selected_encoder"]
        posterior = np.load(
            ROOT / "runs" / f"{problem}_{selected}_joint_ensemble/posterior.npz"
        )
        observed = np.load(ROOT / "data" / f"{problem}.npz")
        rng = np.random.default_rng(8821 + dim)
        for case, row in enumerate(np.flatnonzero(observed["split"] == 3)[:3]):
            unit = posterior["sample_unit"][
                case, rng.choice(512, 128, replace=False)
            ].astype(float)
            name = f"ppc{dim}_case{case}"
            for start in range(0, 128, 100):
                jobs.append((name, start, unit[start : start + 100]))
            information.append((problem, case, row, name, unit))
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=study.init_native,
    ) as pool:
        for future in concurrent.futures.as_completed(
            [pool.submit(study.generate_chunk, job) for job in jobs]
        ):
            print("PPC_NATIVE", future.result(), flush=True)
    reports = []
    rng = np.random.default_rng(8823)
    for problem, case, row, name, unit in information:
        files = sorted((ROOT / "data/native_chunks").glob(f"{name}_*.npz"))
        expected = np.concatenate([np.load(f)["depth"] for f in files])
        source = np.load(ROOT / "data" / f"{problem}.npz")
        observation = source["observed"][row]
        replicated = expected + rng.normal(size=expected.shape) * study.base.SIGMA
        observed_discrepancy = np.sum(
            ((observation - expected) / study.base.SIGMA) ** 2, axis=1
        )
        replicated_discrepancy = np.sum(
            ((replicated - expected) / study.base.SIGMA) ** 2, axis=1
        )
        low, high = np.quantile(replicated, [0.025, 0.975], axis=0)
        true_chi = float(
            np.sum(((observation - source["depth"][row]) / study.base.SIGMA) ** 2)
        )
        report = dict(
            problem=problem,
            case=case,
            row=int(row),
            posterior_draws=128,
            spectral_predictive_tail=float(
                np.mean(replicated_discrepancy >= observed_discrepancy)
            ),
            observed_bins_in_95_predictive_interval=float(
                np.mean((observation >= low) & (observation <= high))
            ),
            known_truth_noise_chi_square=true_chi,
            known_truth_noise_tail=float(chi2.sf(true_chi, 100)),
            scope="Native pRT, selected three-seed ensemble; all unknown control parameters sampled, other nuisance values known by experimental design",
        )
        reports.append(report)
        np.savez_compressed(
            ROOT / "data" / f"{name}.npz",
            expected=expected,
            replicated=replicated,
            observed=observation,
            unit=unit,
        )
    write_json_atomic(
        dict(records=reports), ROOT / "evidence/native_posterior_predictive.json"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["physics", "domain", "models", "references", "prior", "predictive"],
    )
    args = parser.parse_args()
    {
        "physics": physics_audit,
        "domain": domain_audit,
        "models": all_models,
        "references": references,
        "prior": prior_baselines,
        "predictive": predictive,
    }[args.command]()


if __name__ == "__main__":
    main()
