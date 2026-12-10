"""Create the October review figures, six-section talk and evidence summary."""

# ruff: noqa: E402, E501

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import textwrap
import zipfile
from datetime import UTC, datetime
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from run_review_study import ROOT, physical_summary

from coupled_retrieval.data.review_model import TARGET_NAMES, decode
from coupled_retrieval.reproducibility import sha256_file

NAVY, TEAL, ORANGE, MUTED = "#1E3A5F", "#087F8C", "#B45309", "#475569"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)


def load(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(
        ROOT / "figures" / f"{name}.pdf", bbox_inches="tight",
        metadata={"CreationDate": datetime.now(UTC)},
    )
    plt.close(fig)


def main():
    metrics = [load(p) for p in sorted((ROOT / "runs").glob("*_n*_seed*/metrics.json"))]
    references = [
        load(p) for p in sorted((ROOT / "runs").glob("reference*/metrics.json"))
    ]
    if len(metrics) != 21 or len(references) != 12:
        raise RuntimeError(
            f"Expected 21 model fits and 12 reference runs; found {len(metrics)} and {len(references)}"
        )
    if not all("test_nll_unit" in m for m in metrics):
        raise RuntimeError("Run review_analysis.py all before building the delivery")
    prt = load(ROOT / "data/prt_manifest.json")
    if prt["rows"] != 25000 or prt["finite_rows"] != 25000:
        raise RuntimeError("Complete finite pRT dataset required")
    bins = load(ROOT / "evidence/bin_boundary_checks.json")
    matched = load(ROOT / "evidence/matched_comparisons.json")
    calibration = load(ROOT / "evidence/calibration_inventory.json")
    paired = load(ROOT / "evidence/bulk_joint_paired.json")["paired"]
    old = [
        load(ROOT / "runs/archived_iid_sbc" / f"seed{s}_metrics.json")
        for s in (42, 43, 44)
    ]
    lookup = {m["name"]: m for m in metrics}
    index = [m for m in metrics if m["ntrain"] == 20000 and m["mode"] == "joint"]

    # Shared observation operator versus point sampling.
    b = np.load(ROOT / "data/public_bin_integration.npz")
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    axes[0].plot(
        b["wavelength"],
        b["center_sample"][1],
        color=MUTED,
        alpha=0.6,
        label="Centre sample",
    )
    axes[0].plot(
        b["wavelength"],
        b["integrated"][1],
        "o",
        ms=3,
        color=TEAL,
        label="Finite-bin average",
    )
    axes[0].set(
        ylabel="Transit depth (ppm)",
        title="Finite-bin integration of one simulated pRT spectrum",
    )
    axes[0].legend()
    axes[1].plot(
        b["wavelength"], b["center_sample"][1] - b["integrated"][1], color=ORANGE
    )
    axes[1].axhline(0, color=MUTED, lw=0.7)
    axes[1].set(xlabel="Wavelength (micrometres)", ylabel="Difference (ppm)")
    save(fig, "01_instrument_bins")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, m in zip(axes, old, strict=True):
        ranks = np.load(
            ROOT / "runs/archived_iid_sbc" / f"seed{m['seed']}_samples.npz"
        )["ranks"]
        bound = m["simultaneous_dkw_95"]
        ax.axhspan(-bound, bound, color="#E5EBF2", label="95% band across both targets")
        for j, color, label in [
            (0, TEAL, "Interior water"),
            (1, ORANGE, "Atmospheric water"),
        ]:
            u = np.sort(ranks[:, j])
            ax.plot(
                u, np.arange(1, len(u) + 1) / len(u) - u,
                color=color, label=label, ls="-" if j == 0 else "--",
            )
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.set(
            title=f"Seed {m['seed']}",
            xlabel="Randomized posterior rank",
            ylim=(-0.06, 0.06),
        )
    axes[0].set_ylabel("Empirical CDF minus uniform CDF")
    axes[1].legend(fontsize=8, loc="lower center")
    save(fig, "02_archived_iid_sbc")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for kind, color, offset, label in [
        ("reference_repeat", MUTED, -0.18, "Reference versus repeat"),
        ("mdn", TEAL, 0, "MDN versus reference"),
        ("flow", ORANGE, 0.18, "Flow versus reference"),
    ]:
        records = [x for x in matched["comparisons"] if x["kind"] == kind]
        ax.scatter(
            [x["case"] + offset for x in records],
            [x["c2st_accuracy"] for x in records],
            color=color,
            label=label,
            marker={"reference_repeat": "D", "mdn": "o", "flow": "^"}[kind],
            alpha=0.8,
            s=40,
        )
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["Test case 0", "Test case 1", "Test case 2"],
        ylabel="Classifier test accuracy",
        ylim=(0.42, 1.02),
        title="Twelve-target comparison: reference repeats remain distinguishable",
    )
    ax.legend(fontsize=9)
    save(fig, "03_matched_reference")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for backend, mode, color, style, label in [
        ("analytic", "bulk", MUTED, "--s", "Bulk: identical backends"),
        ("analytic", "joint", ORANGE, "-^", "Analytic joint"),
        ("prt", "joint", TEAL, "-o", "pRT joint"),
    ]:
        rows = [
            lookup[f"{backend}_mdn_{mode}_n20000_seed{s}"] for s in (42, 43, 44)
        ]
        values = np.array([m["science_mae_gain"] for m in rows]) * 100
        for j, ax in enumerate(axes):
            ax.plot([42, 43, 44], values[:, j], style, color=color, label=label)
    for ax, title in zip(
        axes, ["Interior water fraction", "Atmospheric log10 H2O"], strict=True
    ):
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(
            title=title,
            xlabel="Initialization seed",
            ylabel="MAE reduction from prior median (%)",
            xticks=[42, 43, 44],
        )
    axes[0].legend(fontsize=8)
    save(fig, "04_bulk_joint")

    curve = [lookup[f"prt_mdn_joint_n{n}_seed42"] for n in (2000, 5000, 10000, 20000)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3))
    axes[0].plot(
        [m["ntrain"] for m in curve],
        [m["test_nll_unit"] for m in curve],
        "o-",
        color=NAVY,
    )
    axes[0].set(
        ylabel="Test NLL (unit-prior measure)",
        title="Conditional density score",
    )
    axes[1].plot(
        [m["ntrain"] for m in curve],
        [100 * m["maximum_coverage_error"] for m in curve],
        "o-",
        color=ORANGE,
    )
    axes[1].axhline(5, color=MUTED, ls="--", label="Study threshold")
    axes[1].set(
        ylabel="Worst coverage miss (pp)",
        title="Coverage across twelve targets",
    )
    for j, color, label in [
        (0, TEAL, "Interior water"),
        (1, ORANGE, "Atmospheric log H2O"),
    ]:
        axes[2].plot(
            [m["ntrain"] for m in curve],
            [100 * m["science_mae_gain"][j] for m in curve],
            "o-",
            color=color,
            label=label,
        )
    axes[2].set(ylabel="MAE reduction from prior (%)", title="Recovery")
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Training simulations")
        ax.set_xticks([2000, 5000, 10000, 20000], ["2k", "5k", "10k", "20k"])
        ax.minorticks_off()
        ax.grid(alpha=0.16)
    fig.suptitle("pRT MDN: initialization seed 42, shared validation and test cases", fontsize=12)
    save(fig, "05_prt_learning_curve")

    labels = [f"{m['backend']} {m['kind']} s{m['seed']}" for m in index]
    values = np.array([m["sbc_ks_deviation"] for m in index])
    bound = index[0]["simultaneous_dkw_95"]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    image = ax.imshow(
        values / bound,
        aspect="auto",
        cmap="YlOrRd",
        vmin=0,
        vmax=max(2, (values / bound).max()),
    )
    for row, column in np.ndindex(values.shape):
        ratio = values[row, column] / bound
        ax.text(
            column, row, f"{ratio:.2f}", ha="center", va="center", fontsize=8,
            color="white" if ratio >= 1.35 else NAVY,
        )
    ax.set_xticks(
        range(12),
        [x.replace("_", " ") for x in TARGET_NAMES],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_title(
        "All twelve coordinates: SBC deviation divided by simultaneous 95% band"
    )
    fig.colorbar(image, ax=ax, label="Ratio above 1 flags a rank discrepancy")
    save(fig, "06_full_dimension_sbc")

    # Joint physical projection fixed to case zero and seed 42, chosen in plan.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for kind, color in [("mdn", TEAL), ("flow", ORANGE)]:
        data = np.load(
            ROOT / "runs" / f"analytic_{kind}_joint_n20000_seed42/posterior_samples.npz"
        )
        physical = physical_summary(data["sample_unit"][0])
        axes[0].hist(
            physical[:, 2],
            bins=25,
            density=True,
            histtype="step",
            color=color,
            label=kind.upper(),
        )
        axes[1].hist(
            np.log10(physical[:, 5]),
            bins=25,
            density=True,
            histtype="step",
            color=color,
            label=kind.upper(),
        )
    ref = np.concatenate(
        [
            np.load(
                ROOT
                / "runs"
                / f"reference_refined_case0_seed{s}/posterior_rejuvenated.npz"
            )["unit"][:, 1:]
            for s in (3303, 4404)
        ]
    )
    physical = physical_summary(ref)
    axes[0].hist(
        physical[:, 2],
        bins=40,
        density=True,
        histtype="step",
        color=NAVY,
        lw=1.8,
        label="Matched reference",
    )
    axes[1].hist(
        np.log10(physical[:, 5]),
        bins=40,
        density=True,
        histtype="step",
        color=NAVY,
        lw=1.8,
        label="Matched reference",
    )
    truth = physical_summary(data["truth_unit"][:1])[0]
    axes[0].axvline(truth[2], color=MUTED, ls="--", label="Simulated truth")
    axes[1].axvline(np.log10(truth[5]), color=MUTED, ls="--", label="Simulated truth")
    for ax, xlabel in zip(
        axes, ["Interior water mass fraction", "log10 atmospheric H2O VMR"], strict=True
    ):
        ax.set(xlabel=xlabel, ylabel="Marginal density", title="Fixed test case 0")
        ax.legend(fontsize=8)
    fig.suptitle("Analytic pilot, seed 42; reference convergence remains unresolved", fontsize=12)
    save(fig, "07_reference_marginals")

    fig, ax = plt.subplots(figsize=(11, 4.4))
    for m in metrics:
        if m["ntrain"] == 20000 and m["mode"] == "joint" and m["seed"] == 42:
            history = load(ROOT / "runs" / m["name"] / "history.json")["history"]
            ax.plot(
                [h["epoch"] for h in history],
                [h["validation_nll"] for h in history],
                label=f"{m['backend']} {m['kind']}",
                color=TEAL if m["backend"] == "prt" else MUTED,
                ls="-" if m["kind"] == "flow" else "--",
            )
    ax.set(
        xlabel="Epoch",
        ylabel="Validation NLL in standardized target coordinates",
        title="Validation selects the saved state",
    )
    ax.legend(ncol=2, fontsize=9)
    save(fig, "08_training_histories")

    fig, ax = plt.subplots(figsize=(10, 3.3))
    groups = [
        ("analytic", "mdn"),
        ("analytic", "flow"),
        ("prt", "mdn"),
        ("prt", "flow"),
    ]
    for offset, seed, marker in [(-0.13, 42, "o"), (0, 43, "s"), (0.13, 44, "^")]:
        ratios = [
            max(lookup[f"{backend}_{kind}_joint_n20000_seed{seed}"]["sbc_ks_deviation"])
            / lookup[f"{backend}_{kind}_joint_n20000_seed{seed}"]["simultaneous_dkw_95"]
            for backend, kind in groups
        ]
        ax.scatter(
            np.arange(4) + offset, ratios, marker=marker, s=55, label=f"Seed {seed}"
        )
    ax.axhline(1, color=MUTED, ls="--", lw=1)
    ax.set(
        xticks=range(4),
        xticklabels=["Analytic MDN", "Analytic flow", "pRT MDN", "pRT flow"],
        ylabel="Largest rank deviation / 95% band",
        title="All twelve coordinates checked in each fit",
    )
    ax.legend(ncol=3, fontsize=9)
    save(fig, "09_calibration_summary")

    design = np.load(ROOT / "data/design.npz")
    prt_depth = np.load(ROOT / "data/prt_spectra.npz")["noiseless"]
    test_rows = np.flatnonzero(design["split"] == 2)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for case, (ax, row) in enumerate(zip(axes, test_rows, strict=True)):
        parameters = decode(design["unit"][row])
        wave = design["wavelength"]
        ax.plot(
            wave,
            design["noiseless_analytic"][row],
            "--",
            color=MUTED,
            label="Analytic backend",
        )
        ax.plot(wave, prt_depth[row], color=TEAL, label="pRT backend")
        ax.scatter(
            wave,
            prt_depth[row] + design["spectral_noise"][row],
            s=5,
            color=NAVY,
            alpha=0.45,
            label="Noisy pRT observation",
        )
        ax.set(
            xlabel="Wavelength (micrometres)",
            ylabel="Transit depth (ppm)",
            title=f"Test case {case}\nM = {parameters['mass'][0]:.2f} M$_\\oplus$, R$_{{10}}$ = {parameters['radius'][0]:.2f} R$_\\oplus$",
        )
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Same physical cases and reference radius; thermal and opacity treatments differ",
        fontsize=12,
    )
    save(fig, "10_paired_backend_spectra")

    with (ROOT / "reports/run_summary.csv").open("w", newline="") as stream:
        columns = [
            "name",
            "backend",
            "kind",
            "mode",
            "seed",
            "ntrain",
            "epochs",
            "best_epoch",
            "test_nll_unit",
            "maximum_coverage_error",
            "calibration_pass",
            "seconds",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)
    with (ROOT / "reports/parameter_calibration.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "run",
                "parameter",
                "sbc_deviation",
                "simultaneous_dkw_95",
                "coverage50",
                "coverage68",
                "coverage90",
                "coverage95",
            ]
        )
        for m in metrics:
            for j, name in enumerate(TARGET_NAMES):
                writer.writerow(
                    [
                        m["name"],
                        name,
                        m["sbc_ks_deviation"][j],
                        m["simultaneous_dkw_95"],
                        *[
                            m["coverage"][str(level)][j]
                            for level in [0.5, 0.68, 0.9, 0.95]
                        ],
                    ]
                )
    with (ROOT / "reports/physical_calibration.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "run",
                "physical_parameter",
                "sbc_deviation",
                "dkw_95",
                "coverage50",
                "coverage68",
                "coverage90",
                "coverage95",
            ]
        )
        for m in metrics:
            physical = load(ROOT / "runs" / m["name"] / "extra_calibration.json")[
                "physical"
            ]
            for j, name in enumerate(m["physical_parameter_names"]):
                writer.writerow(
                    [
                        m["name"],
                        name,
                        physical["sbc_ks_deviation"][j],
                        physical["simultaneous_dkw_95"],
                        *[
                            physical["coverage"][str(level)][j]
                            for level in [0.5, 0.68, 0.9, 0.95]
                        ],
                    ]
                )

    passes = sum(m["calibration_pass"] for m in metrics)
    physical_passes = sum(m["physical_pass"] for m in calibration["runs"])
    classifier_rejections = sum(
        m["joint_classifier_reject"] for m in calibration["runs"]
    )
    result_lines = [
        "# October review results",
        "",
        "Roddur Das, 2211091. Executed 26 to 27 October 2026.",
        "",
        "## What actually ran",
        "",
        "- 25,000 independent accepted physical cases with matched analytic and real pRT spectra.",
        "- 21 new twelve-target fits: analytic/pRT, bulk/joint MDNs and conditional spline flows, plus the pRT learning curve.",
        "- Twelve Dynesty runs: six initial convergence checks and six refined runs for three fixed analytic cases.",
        "- Fresh independent-prior SBC for three archived PoC checkpoints, 5,000 cases and 512 draws per fit.",
        "- For each new model: 2,000 untouched cases, 512 draws, twelve-coordinate and physical-output calibration, and radius subgroups.",
        "",
        "## Calibration decision",
        "",
        f"{passes} of 21 fits pass the predeclared coordinate-space rule. {physical_passes} pass the additional physical-output rule.",
        "These are simulator-specific diagnostics. Neither a pass nor a good MAE establishes a calibrated physical retrieval.",
        f"The supplemental joint-pair classifier rejects {classifier_rejections}/21 fits after adjustment across fits. Its train/test split is by case; label permutations are within held-out pairs.",
        "",
        "| Run | Worst coverage miss (pp) | Max SBC deviation | Coordinate-space rule | Test NLL, common measure |",
        "|---|---:|---:|:---:|---:|",
    ]
    for m in metrics:
        result_lines.append(
            f"| {m['name']} | {100 * m['maximum_coverage_error']:.2f} | {max(m['sbc_ks_deviation']):.4f} | {'pass' if m['calibration_pass'] else 'fail'} | {m['test_nll_unit']:.3f} |"
        )
    result_lines += [
        "",
        "## Joint, support and conditional checks",
        "",
        "The support check uses 32,000 draws per fit. It asks whether any allowed mass can place the sampled target vector inside the selected radius range, not whether it matches the case's true mass.",
        "Subgroups are four quartiles of observed radius. Their pass counts are descriptive, without adjustment across subgroups or models. They do not replace the predeclared overall rule.",
        "Physical-output joint-distance tests use a different fixed metric from the unit-coordinate tests. Finite-sample decisions can differ, and neither decision proves joint correctness. The minimum physical joint p-value is compared with 0.05/8.",
        "",
        "| Run | Radius support violation (%) | Joint-pair classifier p | Physical-output rule | Min physical joint p | Radius subgroups passing / 4 |",
        "|---|---:|---:|:---:|---:|---:|",
    ]
    for m in metrics:
        extra = load(ROOT / "runs" / m["name"] / "extra_calibration.json")
        subgroup_passes = sum(x["calibration_pass"] for x in extra["observation_radius_subgroups"])
        physical_min_p = min(x["pvalue"] for x in extra["physical"]["tarp_random_point_checks"])
        result_lines.append(
            f"| {m['name']} | {100 * m['radius_support_invalid_fraction']:.3f} | {extra['joint_pair_classifier']['paired_permutation_pvalue']:.4f} | {'pass' if extra['physical']['calibration_pass'] else 'fail'} | {physical_min_p:.5f} | {subgroup_passes} |"
        )
    result_lines += [
        "",
        "## Archived model follow-up",
        "",
        "| Seed | Interior SBC deviation | Atmospheric SBC deviation | Simultaneous band | Rule |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for m in old:
        result_lines.append(
            f"| {m['seed']} | {m['sbc_ks_deviation'][0]:.4f} | {m['sbc_ks_deviation'][1]:.4f} | {m['simultaneous_dkw_95']:.4f} | {'pass' if m['calibration_pass'] else 'fail'} |"
        )
    result_lines += [
        "",
        "## Bin integration and radius boundary",
        "",
        f"All 167 public bin edges were integrated. Response row-sum error: {bins['matrix_row_sum_error']:.3g}.",
        f"Across five demonstration spectra, centre sampling differs from integration by up to {bins['maximum_center_vs_integrated_ppm']:.2f} ppm, RMS {bins['rms_center_vs_integrated_ppm']:.2f} ppm.",
        "The same surrogate radius is supplied to the spectrum at 10 bar. A physical EOS/evolution boundary remains unvalidated.",
        "",
        "## Matched reference runs",
        "",
        "| Case | Seed | Live points | Likelihood calls | Weighted ESS | log Z error | Seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in references:
        result_lines.append(
            f"| {r['case']} | {r['seed']} | {r['nlive']} | {r['ncall']} | {r['effective_samples']:.0f} | {r['logzerr']:.3f} | {r['seconds']:.1f} |"
        )
    result_lines += [
        "",
        "All thirteen simulator coordinates are marginalized, numerically or analytically. No nuisance truth is fixed. Scalar noise scales are recomputed at each proposal.",
        "C2ST and distance results are in evidence/matched_comparisons.json. Compare model-reference values with reference-repeat values before interpreting disagreement.",
        "The three cases assess local comparisons, not population-wide reference accuracy. Reference predictive checks are in evidence/posterior_predictive.json.",
    ]
    repeat = [
        row for row in matched["comparisons"] if row["kind"] == "reference_repeat"
    ]
    reference_note = (
        "Reference-repeat classifier accuracies: "
        + ", ".join(f"case {row['case']}: {row['c2st_accuracy']:.3f}" for row in repeat)
        + "."
    )
    if any(row["c2st_accuracy"] > 0.60 for row in repeat):
        reference_note += (
            " The repeats remain distinguishable. Numerical reference "
            "convergence is unresolved; these comparisons cannot certify estimator accuracy."
        )
    result_lines += [
        "",
        "## Reference convergence disposition",
        "",
        reference_note,
        "Six initial and six refined nested runs, plus 64 conditional-prior moves per refined particle, are all retained. Raw and updated reference-repeat metrics are both in the JSON record.",
        "The initial reference used nominal [0, 1] unit bounds, while the design trims 1e-7 from each endpoint. The refined transform matches the trimmed support exactly; final comparison plots use only those refined references.",
        "",
        "## Reference posterior predictive checks",
        "",
        "These are analytic-reference checks using 256 full nuisance draws per run, not pRT-network posterior predictive validation. The bin fraction compares the observed spectrum with replicated noisy spectra.",
        "",
        "| Case | Refined seed | Spectral chi-square predictive tail | Observed bins inside 95% predictive interval |",
        "|---:|---:|---:|---:|",
    ]
    predictive = load(ROOT / "evidence/posterior_predictive.json")["cases"]
    for item in predictive:
        result_lines.append(
            f"| {item['case']} | {item['seed']} | {item['spectral_chi_square_posterior_predictive_tail']:.4f} | {100 * item['spectral_predictive_95_bin_fraction']:.1f}% |"
        )
    result_lines += [
        "",
        "Case 0 has small predictive tails in both reference runs. This is an additional warning to investigate alongside sampler disagreement; it is not hidden by averaging across cases. These selected-case checks do not establish population-wide predictive calibration.",
        "The saved simulation noise at the known synthetic truth also has chi-square 137.26 over 100 spectral bins, with an upper-tail probability about 0.008. Thus case 0 is already an unusually large noise realization at truth. This diagnostic does not use truth in inference, exclude that case, or resolve reference-repeat disagreement.",
        "",
        "## Paired bulk versus joint comparison",
        "",
        "Positive bulk-minus-joint MAE means the spectrum improves recovery.",
        "",
        "| Backend | Seed | Water MAE difference | 95% paired interval | log H2O MAE difference | 95% paired interval |",
        "|---|---:|---:|---|---:|---|",
    ]
    for p in paired:
        v = p["bulk_minus_joint_mae"]
        lo, hi = p["paired_bootstrap_95"]
        result_lines.append(
            f"| {p['backend']} | {p['seed']} | {v[0]:.4f} | [{lo[0]:.4f}, {hi[0]:.4f}] | {v[1]:.4f} dex | [{lo[1]:.4f}, {hi[1]:.4f}] |"
        )
    for j, label in [(0, "Interior water"), (1, "Atmospheric log H2O")]:
        positive = sum(p["paired_bootstrap_95"][0][j] > 0 for p in paired)
        negative = sum(p["paired_bootstrap_95"][1][j] < 0 for p in paired)
        result_lines += [
            "",
            f"{label}: {positive}/6 paired intervals favor joint, {negative}/6 favor bulk, and {6 - positive - negative}/6 include zero. These six comparisons are correlated through shared test cases. The intervals are unadjusted and do not establish a population-independent or causal information gain.",
        ]
    result_lines += [
        "",
        "## First pRT learning curve",
        "",
        "MDN initialization seed 42; nested training prefixes and the same validation/test cases at every size. This is not a repeated-population scaling law.",
        "",
        "| Training size | Common-measure test NLL | Worst coverage miss (pp) | Water MAE reduction (%) | log H2O MAE reduction (%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for m in curve:
        result_lines.append(
            f"| {m['ntrain']} | {m['test_nll_unit']:.3f} | {100 * m['maximum_coverage_error']:.2f} | {100 * m['science_mae_gain'][0]:.2f} | {100 * m['science_mae_gain'][1]:.2f} |"
        )
    result_lines += [
        "",
        "## Timeline disposition",
        "",
        "| Proposed milestone | Delivered evidence | Remaining scope |",
        "|---|---|---|",
        "| 6 to 12 Oct: bins and boundary | Tested bin integration; 167 public bins; identical declared 10 bar radius | Calibrated throughput and physical common-boundary EOS |",
        "| 13 to 19 Oct: matched reference and SBC | Six initial and six refined nuisance-marginal references; 5k-case archived SBC | Resolve analytic repeat disagreement; matched pRT reference; broader case set |",
        "| 20 to 25 Oct: bulk/joint and learning curves | Paired comparisons; 2k/5k/10k/20k pRT curve | Independent simulation-population repeats and production scaling |",
        "| 26 to 27 Oct: presentation and pilot | Six-section presentation; MDN/flow pilot results and failures | Any deployment depends on validation |",
        "| Full-model calibration study | All twelve targets and fourteen physical output columns evaluated for revised simulator | Physical publication-model calibration remains conditional on missing physics |",
        "",
        "## Limits that affect interpretation",
        "",
        "- The new model replaces free reference radius with age. It uses a revised prior, so differences from the archived PoC cannot be attributed only to network choice.",
        "- The flow is a prior-round conditional Zuko fit. Sequential NPE-C proposal training and 200k production simulations have not run.",
        "- Three model seeds share the same physical design. Per-seed and test-case bootstrap variation do not measure simulation-population variation.",
        "- Joint random-point checks use the fixed metric in EXPERIMENT_PLAN.md. Passing does not prove joint correctness; local rank-C2ST is not claimed.",
        "- The analytic reference is not a pRT reference. Reference posterior predictive spectra include all nuisance parameters, while pRT reference/PPC validation remains separate.",
        "- Flat bin throughput, fixed star radius, independent Gaussian errors and a surrogate interior omit real systematics.",
        "- The trained pilots use 100 fixed bins, one spectral-error pattern and all-valid masks. The separate 167-bin public-data integration does not make these weights directly applicable to that observation. Missing-bin and changed-error performance has not been validated.",
        "- Public K2-18 b data have no training labels and no posterior for that planet is reported.",
        "",
        "## Opacity temperature support",
        "",
    ]
    for item in bins["opacity_temperature_support"]:
        result_lines.append(
            f"- {Path(item['file']).name}: {item['rows_with_layers_outside_table']} profiles contain layers outside [{item['temperature_min']:.1f}, {item['temperature_max']:.1f}] K."
        )
    result_lines += [
        "",
        "The installed pRT CIA implementation uses the nearest endpoint cross-section outside its temperature table. Cold-profile endpoint treatment is an identified modeling limitation.",
        "",
        "## Reproduction and outputs",
        "",
        "Run REPRODUCE.sh in the recorded SBI environment. Completed runs are reused.",
        "See PROJECT_RUNDOWN.md for the full project history, EXPERIMENT_PLAN.md for design choices, reports/*.csv for tables, source for code copies, logs for execution and SHA256SUMS.txt for integrity.",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(result_lines) + "\n")

    def slide(title, subtitle, number):
        fig = plt.figure(figsize=(16, 9), facecolor="#F8FAFC")
        fig.text(0.05, 0.92, title, fontsize=29, weight="bold", color=NAVY)
        fig.text(0.05, 0.86, subtitle, fontsize=15, color=MUTED)
        fig.text(
            0.05,
            0.035,
            "Roddur Das | 2211091 | CS460 Machine Learning | NISER | 27 October 2026",
            fontsize=10,
            color=MUTED,
        )
        fig.text(0.95, 0.035, f"{number}/6", ha="right", fontsize=10, color=MUTED)
        return fig

    def text(fig, paragraphs, x=0.055, y=0.77, width=57, size=18, spacing=0.16):
        for i, paragraph in enumerate(paragraphs):
            fig.text(
                x,
                y - spacing * i,
                textwrap.fill(paragraph, width),
                va="top",
                fontsize=size,
                linespacing=1.45,
            )

    def picture(fig, name, rect):
        ax = fig.add_axes(rect)
        ax.imshow(plt.imread(ROOT / "figures" / f"{name}.png"))
        ax.axis("off")

    with PdfPages(
        ROOT / "Presentation_3.pdf",
        metadata={
            "Title": "Presentation 3: Coupled retrieval results",
            "Author": "Roddur Das",
            "CreationDate": datetime.now(UTC),
        },
    ) as pdf:
        fig = slide(
            "Base papers and problem setup",
            "Joint inference from bulk properties and a transmission spectrum",
            1,
        )
        text(
            fig,
            [
                "Vasist et al. (2023): fast atmospheric posterior estimation with pRT.",
                "Baumeister and Tosi (2023): ExoMDN predicts interior composition from bulk properties.",
                "Question: how much does a spectrum add to interior inference when uncertainty is propagated jointly?",
            ],
            width=57,
        )
        text(
            fig,
            [
                "Input: noisy M and R, fractional errors, and 100 finite spectral bins with depth errors and a mask.",
                "Output: a joint distribution over twelve interior and atmosphere coordinates. Mass is a nuisance variable.",
                "Synthetic labels: 25k independent cases; 20k train, 3k validation, 2k untouched test. Preprocessing uses train rows only.",
            ],
            x=0.54,
            width=52,
        )
        fig.text(
            0.055,
            0.17,
            "Roddur Das | Roll 2211091",
            fontsize=24,
            weight="bold",
            color=TEAL,
        )
        fig.text(
            0.055,
            0.105,
            "Machine Learning, CS460 | Instructor: Dr. Subhankar Mishra",
            fontsize=16,
            color=MUTED,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = slide(
            "Research question and working timeline",
            "Does joint information improve recovery while preserving calibrated uncertainty?",
            2,
        )
        text(
            fig,
            [
                "Scope: twelve-target simulator experiment with a shared radius at 10 bar and integrated instrument bins.",
                "Completed tonight: matched analytic references, fresh SBC, paired bulk/joint fits and pRT learning curves.",
                "The radius surrogate remains approximate. A calibration result is conditional on this simulator and its prior.",
            ],
            width=53,
            size=18,
            spacing=0.16,
        )
        text(
            fig,
            [
                "6 to 12 Oct: finite-bin integration and a common pressure/radius boundary.",
                "13 to 19 Oct: nuisance-marginal reference and fresh independent-prior SBC.",
                "20 to 25 Oct: paired bulk/joint comparisons and first pRT learning curves.",
                "26 to 27 Oct: matched posterior results and the MDN/flow pilot report.",
            ],
            x=0.54,
            width=48,
            size=17,
            spacing=0.14,
        )
        fig.text(
            0.055,
            0.155,
            "These were planned checkpoints. The new numerical work was executed on 26 to 27 October.",
            fontsize=15,
            color=TEAL,
        )
        fig.text(
            0.055,
            0.095,
            "200k production and a K2-18 b sensitivity study follow only after validation.",
            fontsize=16,
            color=MUTED,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = slide(
            "Presentation 2 summary and SBC follow-up",
            "The initial gate passed; independent-prior ranks reveal residual errors",
            3,
        )
        picture(fig, "02_archived_iid_sbc", [0.035, 0.36, 0.93, 0.43])
        text(
            fig,
            [
                "Previously: three 10k analytic PoC fits passed a permissive coverage and recovery gate.",
                "Now: each saved fit evaluated on 5,000 fresh independent cases. Seeds 42 and 44 fail the stricter rank rule; seed 43 passes.",
            ],
            y=0.28,
            width=110,
            size=17,
            spacing=0.1,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = slide(
            "Current results: matched reference and information gain",
            "Nuisance parameters are integrated under the same analytic model and likelihood",
            4,
        )
        picture(fig, "03_matched_reference", [0.025, 0.32, 0.56, 0.48])
        text(
            fig,
            [
                "Interior water: none of six paired 95% MAE intervals exclude zero.",
                "Atmospheric log H2O: analytic joint MDNs improve MAE by 0.49 to 0.52 dex; pRT point differences are 0.002 to 0.007 dex.",
                "Unadjusted paired intervals. These are recovery scores, not calibration results.",
            ],
            x=0.62,
            width=34,
            size=17,
            spacing=0.18,
        )
        fig.text(
            0.055,
            0.23,
            "Six refined Dynesty runs: three fixed cases, two seeds each, 1,500 live points.",
            fontsize=17,
        )
        fig.text(
            0.055,
            0.16,
            "The paired comparisons share 2,000 test cases. Independent simulation-population repeats remain.",
            fontsize=16,
        )
        fig.text(
            0.055,
            0.095,
            "Reference repeats remain distinguishable. A matched pRT reference is also required.",
            fontsize=15,
            color=MUTED,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = slide(
            "Update: pRT learning curves and full-dimension checks",
            "25,000 real pRT spectra; four nested training sizes; all new fits retained",
            5,
        )
        picture(fig, "05_prt_learning_curve", [0.03, 0.46, 0.94, 0.33])
        picture(fig, "09_calibration_summary", [0.045, 0.10, 0.61, 0.34])
        text(
            fig,
            [
                f"Coordinate-space rule: {passes}/21 fits pass.",
                f"Additional physical-output rule: {physical_passes}/21 pass.",
                "Failures are reported alongside recovery and density scores.",
            ],
            x=0.69,
            y=0.39,
            width=29,
            size=15,
            spacing=0.10,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = slide(
            "Limitations, questions and next steps",
            "The simulator checks are not a substitute for physical validation",
            6,
        )
        text(
            fig,
            [
                "Interior physics: replace the volume/envelope surrogate with a pressure-matched EOS/evolution model and quantify discrepancy.",
                "Inference: expand matched references to pRT, investigate failed rank diagnostics and run independent simulation populations.",
                "Observations: add correlated noise, stellar uncertainty and instrument offsets before a named-planet case study.",
                "Feedback requested: prioritize physical fidelity, reference agreement or calibration repair before production scaling.",
            ],
            width=92,
            size=19,
            spacing=0.15,
        )
        fig.text(
            0.055,
            0.105,
            "All weights, draws, metrics, code, logs and caveats are included in the result folder.",
            fontsize=16,
            color=TEAL,
        )
        pdf.savefig(fig)
        plt.close(fig)

    notes = """# Presentation 3 speaking notes

## Slide 1: base papers and setup
Introduce yourself as Roddur Das, roll 2211091. Explain that atmospheric and
interior methods each use part of the evidence. The project connects them in
one probability model. Read the exact input and output from the slide. Explain
that synthetic planets provide labels, while public observations have no known
interior label. The new full-dimension experiment uses twelve targets and a
marginalized mass nuisance. Its simulator remains approximate.

## Slide 2: question and timeline
Ask whether the spectrum adds information while uncertainty remains reliable.
Explain that the timeline listed deliverables, and these runs were executed
tonight rather than retroactively on those dates. The radius at 10 bar is
numerically shared, but the solid/envelope law still needs physical validation.
Distinguish this experiment from 200k production training and a real planet.

## Slide 3: previous result and follow-up
The first experiment passed a permissive gate. A nominal coverage curve can
look good while the posterior ranks have a systematic shape error. Fresh
independent-prior cases resolve that issue without reusing training planets.
Explain the horizontal reference band and the ECDF-minus-uniform curves.
Seeds 42 and 44 fail this stricter rule. Keep that failure in the talk.

## Slide 4: matched posterior and bulk/joint comparison
The old oracle fixed nuisance truth. The new reference integrates all thirteen
coordinates under the same likelihood and selected prior. Its error bars are
evaluated from the candidate planet, matching the observation simulation.
Two reference seeds check numerical stability. A classifier should find it
difficult to separate samples from the same posterior. Interpret model accuracy
against the repeat-reference baseline, not an isolated 0.5 target. Explain the
right-hand paired recovery summary; the full bulk/joint recovery plot is
figure 04. Better MAE does not imply correct uncertainty.
All six interior-water paired intervals include zero. The current MDN study
does not demonstrate an extra water-recovery benefit from the spectrum.
That is not proof that the spectrum contains no useful interior information.
The refined reference repeats also remain distinguishable, so they cannot
certify the estimator's accuracy. Keep both limitations visible.

## Slide 5: new pRT training and full calibration
These spectra actually ran through pRT with pinned opacity tables and finite
bin integration. The learning curve holds the test cases fixed while training
size changes. Explain the density score, coverage miss and recovery panels.
The lower plot summarizes the largest rank deviation across all twelve
coordinates for each fit. A value above one exceeds the simultaneous rank
band. The full parameter heatmap is figure 06. Read the exact pass count from
the slide. All fits and
failed checks remain in the archive. The flow is a conditional prior-round
Zuko fit; no sequential proposal-correction run is claimed.

## Slide 6: limits and questions
The physical radius law, realistic observational nuisances and matched pRT
reference remain the main scientific gaps. Shared-data initialization seeds
measure optimizer variability, not a complete population robustness study.
Ask which of physical fidelity, sampler agreement or calibration repair should
take priority before the final review. Direct detailed questions to RESULTS.md,
PROJECT_RUNDOWN.md, the CSV tables and the raw run folders.

## Questions to prepare for

Why use ML? Interior and atmosphere parameters can compensate for one another,
so a single best estimate is insufficient. A conditional density model learns
from simulations and can reuse that training for new observations. This may
reduce repeated retrieval cost, but it cannot correct missing physics or make
an uninformative observation informative.

What does calibration mean here? A 90% interval should contain the known truth
for roughly 90% of independent simulated cases. In SBC, the truth's position
among posterior draws should be uniform across cases. The simultaneous band
accounts for checking twelve coordinates. Joint-distance and parameter/data
pair checks complement the marginal tests, which can miss dependence errors.
These checks concern the simulator population, not the truth of its physics.

Why replace free radius with age? An independent reference radius removes the
intended interior-to-spectrum link. The new radius is derived from composition,
mass, temperature and age and passed to pRT at the declared pressure.

Is the full physical model finished? The twelve-target simulator study is run
and diagnosed. A physically validated EOS boundary and realistic nuisance
model are still needed for publication or a named planet.

Was a public spectrum used for training? No. Simulations provide labels. The
public K2-18 b bins are used to check integration and are reserved for later
sensitivity work.

Did any failed run disappear? No. Validation selects epochs, not seeds. The
interrupted width-timing run, unsuccessful diagnostics and all selected states
are preserved in the records.
"""
    (ROOT / "WHAT_TO_SAY.md").write_text(notes)
    if shutil.which("pdfunite"):
        subprocess.run(
            [
                "pdfunite",
                *[str(path) for path in sorted((ROOT / "figures").glob("*.pdf"))],
                str(ROOT / "Calibration_Study_Figures.pdf"),
            ],
            check=True,
        )
    tex = [
        r"\documentclass[aspectratio=169]{beamer}",
        r"\usepackage{graphicx}",
        r"\title{Coupled interior and atmosphere retrieval}",
        r"\subtitle{Presentation 3: Mid-Project Review}",
        r"\author{Roddur Das, Roll 2211091}",
        r"\date{27 October 2026}",
        r"\begin{document}",
    ]
    for title, body in [
        (
            "Base paper and problem setup",
            "Vasist et al. (2023): atmosphere NPE. Baumeister and Tosi (2023): ExoMDN interiors. Input: noisy mass, radius and 100 finite spectral bins. Output: twelve-target joint posterior. Synthetic labels; training-only preprocessing.",
        ),
        (
            "Research question and tentative timeline",
            "Does the spectrum improve inference while preserving calibration? 25k matched simulator cases, nuisance-marginal analytic references and pRT learning curves. Physical EOS, nuisance realism and pRT references remain.",
        ),
        (
            "Presentation 2 summary",
            "Three archived analytic fits passed the loose gate. Fresh 5k-case independent-prior SBC rejects seeds 42 and 44 under the stricter rule.",
        ),
        (
            "Results",
            f"Six initial and six refined reference runs. Twenty-one new fits. Coordinate calibration rule: {passes}/21 pass. Physical-output rule: {physical_passes}/21 pass. See the figure PDFs and RESULTS.md.",
        ),
        (
            "Update and next steps",
            "25k real pRT spectra and 2k/5k/10k/20k learning curves completed. Replace surrogate boundary physics, repair calibration failures, extend matched pRT references and repeat on independent simulation populations.",
        ),
        (
            "Limitations and questions",
            "Fixed stellar radius, independent noise, top-hat throughput, approximate interior and limited reference case count. Sequential 200k production training and real K2-18 b inference are not claimed.",
        ),
    ]:
        tex += [r"\begin{frame}{" + title + "}", body, r"\end{frame}"]
    tex.append(r"\end{document}")
    (ROOT / "Presentation_3.tex").write_text("\n".join(tex) + "\n")
    (ROOT / "START_HERE.md").write_text("""# Presentation 3 result folder

Open **Presentation_3.pdf** for the six-section talk matching the supplied
template. Read **WHAT_TO_SAY.md** for the speaking guide.

- **RESULTS.md**: measured results, pass/fail decisions and timeline disposition.
- **PROJECT_RUNDOWN.md**: project history, methods, corrections and caveats.
- **EXPERIMENT_PLAN.md**: choices recorded before new test evaluation.
- **figures/**: ten scientific figures in PNG and vector PDF.
- **reports/**: CSV tables for every fit and parameter.
- **runs/**: weights, fixed transforms, histories, posterior samples and metrics.
- **data/**: physical design, analytic/pRT spectra, response operators and manifests.
- **logs/**: actual command output, including the interrupted width timing run.
- **evidence/**: environment, input presentations, tests and comparison records.
- **source/**: copies of the source used to generate this archive.
- **REPRODUCE.sh**: exact execution steps; existing completed jobs are reused.

The PDF is built with Matplotlib for offline use. Presentation_3.tex is an
editable Beamer companion preserving the supplied template sections; no LaTeX
compilation is claimed. The portable ZIP contains the talk, notes, figures,
reports and small evidence, while large numerical archives remain here.

The twelve-target simulator calibration study is distinct from a physically
validated publication retrieval. RESULTS.md records what passed and failed.
""")
    repo = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/run_review_study.py",
        "scripts/review_analysis.py",
        "scripts/review_archived_sbc.py",
        "scripts/schedule_review_runs.py",
        "scripts/build_review_delivery.py",
        "scripts/refine_review_reference.py",
        "scripts/finalize_review_delivery.py",
        "scripts/seal_review_delivery.py",
        "coupled_retrieval/data/instrument.py",
        "coupled_retrieval/data/review_model.py",
        "tests/test_review_model.py",
    ]
    for source in sources:
        destination = ROOT / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / source, destination)
    # Preserve the complete project code and contracts as well as new scripts.
    for dirname in ("coupled_retrieval", "config", "docs", "tests"):
        for source in (repo / dirname).rglob("*"):
            if not source.is_file() or "__pycache__" in source.parts:
                continue
            destination = ROOT / "source" / source.relative_to(repo)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for filename in (
        "pyproject.toml",
        "environment.yml",
        "environment-poc-lock.yml",
        "requirements-full-lock.txt",
        "README.md",
    ):
        shutil.copy2(repo / filename, ROOT / "source" / filename)
    metadata = dict(
        built_at_utc=datetime.now(UTC).isoformat(),
        model_fits=len(metrics),
        reference_runs=len(references),
        prt_rows=prt["rows"],
        chart_rule_passes=passes,
        physical_rule_passes=physical_passes,
        scope="Revised twelve-target simulator experiment",
        not_completed=[
            "Pressure-matched physical EOS",
            "Nuisance-marginal pRT references",
            "200k sequential production training",
            "Named-planet sensitivity study",
        ],
    )
    (ROOT / "evidence/delivery_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    for file in (ROOT / "runs").rglob("*.json"):
        destination = ROOT / "evidence/run_metrics" / file.relative_to(ROOT / "runs")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)
    for filename in ("design_manifest.json", "prt_manifest.json"):
        shutil.copy2(ROOT / "data" / filename, ROOT / "evidence" / filename)
    checkpoint_directory = ROOT / "evidence/archived_checkpoints"
    checkpoint_directory.mkdir(exist_ok=True)
    for seed in (42, 43, 44):
        original = repo / f"artifacts/poc_noleak_seed{seed}/best_model.pt"
        if original.exists():
            shutil.copy2(original, checkpoint_directory / f"seed{seed}.pt")
    with zipfile.ZipFile(
        ROOT / "Presentation_3_Portable.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(ROOT.rglob("*")):
            if (
                not path.is_file()
                or path.suffix == ".zip"
                or path.name == "SHA256SUMS.txt"
            ):
                continue
            rel = path.relative_to(ROOT)
            if rel.parts[0] in ("runs", "data"):
                continue
            archive.write(path, str(rel))
    paths = [
        p for p in sorted(ROOT.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"
    ]
    (ROOT / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(ROOT)}\n" for p in paths)
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
