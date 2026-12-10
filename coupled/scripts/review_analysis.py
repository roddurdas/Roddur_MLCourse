"""Post-run comparisons, bin checks and exports for the October review."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from run_review_study import (
    ROOT,
    WAVE,
    diagnostics,
    physical_summary,
)
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.petitradtrans_adapter import compute_tp_profile
from coupled_retrieval.data.public_data import load_cds_fig4
from coupled_retrieval.data.review_model import (
    PHYSICAL_NAMES,
    decode,
    feasible_radius_support,
)
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic


def bin_checks():
    repo = Path(__file__).resolve().parents[1]
    old = np.load(
        repo.parent / "midway_presentation_2026-10-05/evidence/prt_demo_spectra.npz"
    )
    frame = load_cds_fig4(repo / "data/public/k218b_jwst_fig4.dat")
    wave = old["wavelengths_um"]
    lower = (frame.wavelength_um - frame.wavelength_half_width_um).to_numpy()
    upper = (frame.wavelength_um + frame.wavelength_half_width_um).to_numpy()
    matrix = bin_response_matrix(wave, lower, upper)
    binned = old["depth_ppm"] @ matrix.T
    center = np.array(
        [np.interp(frame.wavelength_um, wave, y) for y in old["depth_ppm"]]
    )
    np.savez_compressed(
        ROOT / "data/public_bin_integration.npz",
        response=matrix,
        lower=lower,
        upper=upper,
        wavelength=frame.wavelength_um.to_numpy(),
        integrated=binned,
        center_sample=center,
    )
    design = np.load(ROOT / "data/design.npz")
    p = decode(design["unit"])
    pressure = np.geomspace(1e-6, 100, 100)
    mins = []
    maxs = []
    for i in range(len(design["unit"])):
        tp = compute_tp_profile(
            p["teq"][i], p["kappa"][i], p["gamma"][i], pressure, p["gravity"][i]
        )
        mins.append(tp.min())
        maxs.append(tp.max())
    mins = np.array(mins)
    maxs = np.array(maxs)
    np.savez_compressed(
        ROOT / "data/temperature_support.npz",
        profile_minimum_k=mins,
        profile_maximum_k=maxs,
        h2_he_cia_endpoint_flag=mins < 200,
    )
    # HITEMP table has an explicit sampled temperature range. pRT handles
    # out-of-table values internally; flag every such profile for interpretation.
    import h5py
    from run_review_study import OPACITIES

    opacity = []
    for path in OPACITIES.rglob("*.h5"):
        with h5py.File(path) as file:
            if "t" in file:
                t = file["t"][...]
                opacity.append(
                    dict(
                        file=str(path),
                        temperature_min=float(t.min()),
                        temperature_max=float(t.max()),
                        rows_with_layers_outside_table=int(
                            np.sum((mins < t.min()) | (maxs > t.max()))
                        ),
                    )
                )
    write_json_atomic(
        dict(
            public_bins=len(frame),
            matrix_row_sum_error=float(abs(matrix.sum(1) - 1).max()),
            maximum_center_vs_integrated_ppm=float(abs(center - binned).max()),
            rms_center_vs_integrated_ppm=float(
                np.sqrt(np.mean((center - binned) ** 2))
            ),
            reference_pressure_bar=10.0,
            same_interior_radius_passed_to_spectrum=True,
            selected_radius_range=[float(p["radius"].min()), float(p["radius"].max())],
            opacity_temperature_support=opacity,
            caveat=(
                "Top-hat bins and flat stellar flux. The surrogate-to-10-bar "
                "identification remains approximate; numerical consistency "
                "does not validate an EOS."
            ),
        ),
        ROOT / "evidence/bin_boundary_checks.json",
    )


def distance_checks(a, b, seed=42):
    rng = np.random.default_rng(seed)
    count = min(512, len(a), len(b))
    a = a[rng.choice(len(a), count, replace=False)]
    b = b[rng.choice(len(b), count, replace=False)]
    x = np.concatenate((a, b))
    y = np.r_[np.zeros(count), np.ones(count)]
    classifier = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=12, max_depth=8, n_jobs=1, random_state=seed
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = cross_val_score(classifier, x, y, cv=folds)
    energy = float(2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean())
    return dict(
        c2st_accuracy=float(scores.mean()),
        c2st_fold_std=float(scores.std()),
        n_each=count,
        energy_distance_squared=energy,
        marginal_wasserstein=[
            float(wasserstein_distance(a[:, j], b[:, j])) for j in range(a.shape[1])
        ],
        caveat=(
            "Classifier accuracy is descriptive. Nested samples have "
            "resampling dependence; compare against reference-repeat values."
        ),
    )


def reference_paths(case):
    refined = [
        ROOT / "runs" / f"reference_refined_case{case}_seed{s}" for s in (3303, 4404)
    ]
    if all((path / "metrics.json").exists() for path in refined):
        return refined
    return [ROOT / "runs" / f"reference_case{case}_seed{s}" for s in (1101, 2202)]


def rejuvenate_references():
    from coupled_retrieval.baselines.review_rejuvenation import (
        conditional_interior_moves,
    )

    for directory in sorted((ROOT / "runs").glob("reference_refined*")):
        if not (directory / "metrics.json").exists():
            continue
        source = directory / "posterior.npz"
        destination = directory / "posterior_rejuvenated.npz"
        record = directory / "rejuvenation.json"
        if destination.exists() and record.exists():
            continue
        data = np.load(source)
        seed = int(directory.name.rsplit("seed", 1)[1])
        samples, report = conditional_interior_moves(
            data["unit"], steps=64, seed=seed + 70000
        )
        np.savez_compressed(destination, unit=samples, truth=data["truth"])
        report.update(
            base_posterior_sha256=sha256_file(source),
            posterior_draws=len(samples),
            seed=seed + 70000,
        )
        write_json_atomic(report, record)


def reference_file(directory):
    updated = directory / "posterior_rejuvenated.npz"
    return updated if updated.exists() else directory / "posterior.npz"


def matched_comparison():
    comparisons = []
    for case in (0, 1, 2):
        ref = []
        for path in reference_paths(case):
            if not (path / "posterior.npz").exists():
                continue
            ref.append(np.load(reference_file(path))["unit"][:, 1:])
        if len(ref) != 2:
            continue
        comparisons.append(
            dict(
                case=case,
                kind="reference_repeat",
                reference_paths=[str(path) for path in reference_paths(case)],
                **distance_checks(*ref),
            )
        )
        raw = [
            np.load(path / "posterior.npz")["unit"][:, 1:]
            for path in reference_paths(case)
        ]
        comparisons.append(
            dict(case=case, kind="raw_reference_repeat", **distance_checks(*raw))
        )
        initial = [
            ROOT / "runs" / f"reference_case{case}_seed{s}/posterior.npz"
            for s in (1101, 2202)
        ]
        if all(path.exists() for path in initial):
            comparisons.append(
                dict(
                    case=case,
                    kind="initial_reference_repeat",
                    **distance_checks(
                        *[np.load(path)["unit"][:, 1:] for path in initial]
                    ),
                )
            )
        for kind in ("mdn", "flow"):
            for seed in (42, 43, 44):
                path = (
                    ROOT
                    / "runs"
                    / f"analytic_{kind}_joint_n20000_seed{seed}"
                    / "posterior_samples.npz"
                )
                if path.exists():
                    samples = np.load(path)["sample_unit"][case]
                    comparisons.append(
                        dict(
                            case=case,
                            kind=kind,
                            seed=seed,
                            **distance_checks(samples, np.concatenate(ref)),
                        )
                    )
    write_json_atomic(
        dict(
            comparisons=comparisons,
            metric_coordinates="Fixed prior unit chart of all twelve targets",
            case_selection=(
                "First three untouched analytic test cases, fixed in advance"
            ),
            applicability=(
                "Revised analytic simulator only; "
                "pRT matched-reference inference remains separate"
            ),
        ),
        ROOT / "evidence/matched_comparisons.json",
    )


def posterior_predictive_analytic():
    from run_review_study import EDGES, SIGMA
    from scipy.stats import chi2

    from coupled_retrieval.data.review_model import analytic_depth, log_likelihood

    design = np.load(ROOT / "data/design.npz")
    wave = np.geomspace(0.6, 5.3, 1000)
    response = bin_response_matrix(wave, EDGES[:-1], EDGES[1:])
    rng = np.random.default_rng(880)
    records = []
    for case in (0, 1, 2):
        index = int(np.flatnonzero(design["split"] == 2)[case])
        observation = np.r_[design["scalars"][index, :2], design["analytic"][index]]
        truth_noise_chi_square = float(
            np.sum((design["spectral_noise"][index] / SIGMA) ** 2)
        )
        for reference_directory in reference_paths(case):
            seed = int(reference_directory.name.rsplit("seed", 1)[1])
            path = reference_file(reference_directory)
            if not path.exists():
                continue
            unit = np.load(path)["unit"]
            unit = unit[rng.choice(len(unit), 256, replace=False)]
            p = decode(unit)
            expected = analytic_depth(unit, wave) @ response.T
            replicated = expected + rng.normal(size=expected.shape) * SIGMA
            lo, hi = np.quantile(replicated, [0.025, 0.975], axis=0)
            residual = (observation[2:] - expected) / SIGMA
            observed_discrepancy = np.sum(residual**2, axis=1)
            replicate_discrepancy = np.sum(
                ((replicated - expected) / SIGMA) ** 2, axis=1
            )
            records.append(
                dict(
                    case=case,
                    seed=seed,
                    n_draws=256,
                    known_synthetic_truth_noise_chi_square=truth_noise_chi_square,
                    known_synthetic_truth_noise_tail=float(
                        chi2.sf(truth_noise_chi_square, len(SIGMA))
                    ),
                    spectral_predictive_95_bin_fraction=float(
                        np.mean((observation[2:] >= lo) & (observation[2:] <= hi))
                    ),
                    spectral_chi_square_posterior_predictive_tail=float(
                        np.mean(replicate_discrepancy >= observed_discrepancy)
                    ),
                    median_log_likelihood=float(
                        np.median(
                            [
                                log_likelihood(u, observation, wave, response, SIGMA)
                                for u in unit
                            ]
                        )
                    ),
                    mean_mass=float(p["mass"].mean()),
                )
            )
            np.savez_compressed(
                path.parent / "posterior_predictive.npz",
                wavelength=WAVE,
                observed=observation[2:],
                replicated=replicated,
                expected=expected,
            )
    write_json_atomic(
        dict(
            cases=records,
            scope=(
                "Matched-reference posterior predictive; "
                "all nuisance coordinates sampled"
            ),
        ),
        ROOT / "evidence/posterior_predictive.json",
    )


def joint_classifier_check(samples, truth, observation_features, seed=716):
    """Held-out joint-pair classifier with case-wise test-label permutations.

    Compare (true theta, x) against (posterior draw, x). An exact conditional
    posterior gives the same joint distribution. Split cases before duplicating
    x so no observation enters both classifier training and testing. Permuting
    the two held-out labels within each case preserves their dependence.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(truth))
    training, testing = order[:1400], order[1400:]
    real = np.column_stack((truth, observation_features))
    estimated = np.column_stack((samples[:, 0], observation_features))
    classifier = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=10, n_jobs=1, random_state=seed
    )
    classifier.fit(
        np.concatenate((real[training], estimated[training])),
        np.r_[np.zeros(len(training)), np.ones(len(training))],
    )
    real_prediction = classifier.predict(real[testing])
    estimated_prediction = classifier.predict(estimated[testing])
    accuracy_by_case = (
        (real_prediction == 0).astype(float) + (estimated_prediction == 1).astype(float)
    ) / 2
    accuracy = accuracy_by_case.mean()
    deviations = accuracy_by_case - 0.5
    permutations = np.mean(
        rng.choice([-1, 1], size=(9999, len(testing))) * deviations, axis=1
    )
    pvalue = (1 + np.sum(abs(permutations) >= abs(accuracy - 0.5))) / 10000
    return dict(
        accuracy=float(accuracy),
        paired_permutation_pvalue=float(pvalue),
        classifier_train_cases=len(training),
        classifier_test_cases=len(testing),
        labels_permuted_within_case=True,
        permutations=9999,
        familywise_threshold_21_fits=0.05 / 21,
        reject_familywise_05=bool(pvalue < 0.05 / 21),
        interpretation=(
            "Supplemental joint-pair diagnostic, not local rank-C2ST; "
            "non-rejection is not affirmative validation"
        ),
    )


def extra_calibration():
    torch.set_num_threads(1)
    design = np.load(ROOT / "data/design.npz")
    all_runs = []
    for folder in sorted((ROOT / "runs").glob("*_n*_seed*")):
        if not (folder / "metrics.json").exists():
            continue
        metrics = json.loads((folder / "metrics.json").read_text())
        data = np.load(folder / "posterior_samples.npz")
        samples = data["sample_unit"].astype(float)
        truth = data["truth_unit"]
        # Physical marginals supplement chart diagnostics. Closures mean the
        # fourteen physical columns are dependent, but each rank is still valid.
        phys = physical_summary(samples)
        physical_truth = physical_summary(truth)
        feasibility = feasible_radius_support(phys[:, ::32].reshape(-1, 14))
        metrics["radius_support_draws_checked"] = len(feasibility)
        metrics["radius_support_invalid_fraction"] = float(np.mean(~feasibility))
        metrics["physical_finite"] = bool(np.isfinite(phys).all())
        metrics["maximum_interior_closure_error"] = float(
            abs(phys[..., :4].sum(-1) - 1).max()
        )
        metrics["maximum_atmosphere_closure_error"] = float(
            abs(phys[..., 4:9].sum(-1) - 1).max()
        )
        checkpoint = torch.load(folder / "best_model.pt", weights_only=True)
        sc = design["scalars"][data["test_rows"], :2]
        if metrics["mode"] == "joint":
            raw_depth = (
                design["analytic"][data["test_rows"]]
                if metrics["backend"] == "analytic"
                else np.load(ROOT / "data/prt_spectra.npz")["noiseless"][
                    data["test_rows"]
                ]
                + design["spectral_noise"][data["test_rows"]]
            )
            observation_features = np.column_stack((sc, raw_depth))
        else:
            observation_features = sc
        joint_classifier = joint_classifier_check(samples, truth, observation_features)
        scales = np.asarray(checkpoint["stats"]["target_scale"])
        # Use the same density measure for every learning-curve point.
        metrics["test_nll_unit"] = float(
            metrics["test_nll"]
            + np.mean(np.sum(np.log(scales) + np.log(truth) + np.log1p(-truth), axis=1))
        )
        metrics["physical_parameter_names"] = list(PHYSICAL_NAMES)
        metrics["rank_mean"] = data["ranks"].mean(axis=0).tolist()
        metrics["rank_variance"] = data["ranks"].var(axis=0).tolist()
        science_samples = np.stack(
            (phys[..., 2], np.log10(np.maximum(phys[..., 5], 1e-30))), axis=-1
        )
        science_truth = np.stack(
            (physical_truth[..., 2], np.log10(physical_truth[..., 5])), axis=-1
        )
        training_prior = physical_summary(design["unit"][: metrics["ntrain"], 1:])
        prior_medians = np.array(
            [np.median(training_prior[:, 2]), np.median(np.log10(training_prior[:, 5]))]
        )
        prediction = np.median(science_samples, axis=1)
        prior_errors = abs(science_truth - prior_medians)
        errors = abs(prediction - science_truth)
        metrics["science_names"] = ["interior_water_fraction", "log10_h2o_vmr"]
        metrics["science_mae"] = errors.mean(0).tolist()
        metrics["science_prior_mae"] = prior_errors.mean(0).tolist()
        metrics["science_mae_gain"] = (
            1 - errors.mean(0) / prior_errors.mean(0)
        ).tolist()
        np.savez_compressed(
            folder / "science_errors.npz",
            absolute_error=errors,
            prior_error=prior_errors,
            prediction=prediction,
            truth=science_truth,
        )
        write_json_atomic(metrics, folder / "metrics.json")
        scale = np.array([1] * 9 + [1000, 9, 1, 20, 100])
        report, _ = diagnostics(
            phys / scale, physical_truth / scale, metrics["seed"] + 300000
        )
        report["note"] = (
            "Physical 14-column marginals with exact simplex closures; "
            "joint random-point metric uses fixed documented scaling"
        )
        subgroups = []
        observed_radius = design["scalars"][data["test_rows"], 1]
        edges = np.quantile(observed_radius, [0, 0.25, 0.5, 0.75, 1])
        for j in range(4):
            mask = (observed_radius >= edges[j]) & (
                observed_radius <= edges[j + 1]
                if j == 3
                else observed_radius < edges[j + 1]
            )
            sub, _ = diagnostics(samples[mask], truth[mask], metrics["seed"] + j)
            subgroups.append(
                dict(
                    radius_quartile=j + 1,
                    observed_radius_bounds=edges[j : j + 2].tolist(),
                    **sub,
                )
            )
        write_json_atomic(
            dict(
                physical=report,
                observation_radius_subgroups=subgroups,
                joint_pair_classifier=joint_classifier,
            ),
            folder / "extra_calibration.json",
        )
        all_runs.append(
            dict(
                name=metrics["name"],
                chart_pass=metrics["calibration_pass"],
                physical_pass=report["calibration_pass"],
                maximum_physical_sbc=max(report["sbc_ks_deviation"]),
                joint_classifier_reject=joint_classifier["reject_familywise_05"],
            )
        )
    write_json_atomic(dict(runs=all_runs), ROOT / "evidence/calibration_inventory.json")
    paired = []
    rng = np.random.default_rng(901)
    for backend in ("analytic", "prt"):
        for seed in (42, 43, 44):
            bulk = ROOT / "runs" / f"{backend}_mdn_bulk_n20000_seed{seed}"
            joint = ROOT / "runs" / f"{backend}_mdn_joint_n20000_seed{seed}"
            if (
                not (bulk / "science_errors.npz").exists()
                or not (joint / "science_errors.npz").exists()
            ):
                continue
            difference = (
                np.load(bulk / "science_errors.npz")["absolute_error"]
                - np.load(joint / "science_errors.npz")["absolute_error"]
            )
            bootstrap = np.array(
                [
                    difference[rng.integers(0, len(difference), len(difference))].mean(
                        0
                    )
                    for _ in range(1000)
                ]
            )
            paired.append(
                dict(
                    backend=backend,
                    seed=seed,
                    n_cases=len(difference),
                    bulk_minus_joint_mae=difference.mean(0).tolist(),
                    paired_bootstrap_95=np.quantile(
                        bootstrap, [0.025, 0.975], axis=0
                    ).tolist(),
                )
            )
    write_json_atomic(
        dict(
            paired=paired, meaning="Positive difference means joint model has lower MAE"
        ),
        ROOT / "evidence/bulk_joint_paired.json",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["bins", "compare", "calibration", "all"])
    args = parser.parse_args()
    if args.stage in ("bins", "all"):
        bin_checks()
    if args.stage in ("compare", "all"):
        rejuvenate_references()
        matched_comparison()
        posterior_predictive_analytic()
    if args.stage in ("calibration", "all"):
        extra_calibration()


if __name__ == "__main__":
    main()
