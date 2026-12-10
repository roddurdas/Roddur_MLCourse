"""Figures, measured report and six-section course presentation for follow-up."""

# ruff: noqa: E402, E501
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import textwrap
from datetime import UTC, datetime

import matplotlib
import rescue_analysis as analysis

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator

ROOT, OLD, REPO = analysis.ROOT, analysis.OLD, analysis.study.REPO
NAVY, TEAL, ORANGE, GRAY, PURPLE = "#1E3A5F", "#087F8C", "#B45309", "#475569", "#6D28D9"
ENCODERS = ("cnn", "flat", "shape")
COLORS = dict(cnn=GRAY, flat=NAVY, shape=TEAL)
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
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def load(path):
    return json.loads(path.read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(
        ROOT / "figures" / f"{name}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": datetime.now(UTC)},
    )
    plt.close(fig)


def selected(problem):
    return load(ROOT / "evidence" / f"selection_{problem}.json")["selected_encoder"]


def ensemble_name(problem, mode="joint"):
    return f"{problem}_{selected(problem)}_{mode}_ensemble"


def figures(records, physics, references, predictive):
    lookup = {r["name"]: r for r in records}
    fig, ax = plt.subplots(figsize=(12, 3.4))
    for row in physics["native_jacobian"]:
        if row["step"] != 1e-4:
            continue
        ax.semilogy(
            range(1, 5),
            row["relative_singular_values"],
            "o-",
            label=f"Fixed physical case {row['case']}",
        )
    ax.set(
        xticks=[1, 2, 3, 4],
        xlabel="Interior observation-Jacobian singular value",
        ylabel="Value relative to the largest",
        title="Four interior/age coordinates enter through one radius",
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.15)
    save(fig, "01_interior_identifiability")

    data = np.load(ROOT / "data/sensitivity.npz")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.7))
    titles = [
        "Change atmospheric water",
        "Change equilibrium temperature",
        "Change cloud pressure",
    ]
    labels = [
        ["log H2O = -6", "log H2O = -4", "log H2O = -2"],
        ["400 K", "650 K", "900 K"],
        ["log Pcloud = -4", "log Pcloud = -2", "log Pcloud = 0"],
    ]
    for j, ax in enumerate(axes):
        curves = data[f"parameter{j}"]
        ax.fill_between(
            data["wavelength"],
            curves[4] - data["sigma"],
            curves[4] + data["sigma"],
            color="#E2E8F0",
            label="Central case +/-1 sigma",
        )
        for k, color, style, label in zip(
            [0, 4, 8], [GRAY, TEAL, ORANGE], ["--", "-", ":"], labels[j], strict=True
        ):
            ax.plot(data["wavelength"], curves[k], style, color=color, label=label)
        ax.set(
            xlabel="Wavelength (micrometres)",
            ylabel="Transit depth (ppm)",
            title=titles[j],
        )
        ax.legend(fontsize=7.5)
    save(fig, "02_native_spectral_sensitivity")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3))
    for ax, problem, title in zip(
        axes,
        ["control2", "control3", "full_r10"],
        ["Two unknowns", "Add unknown clouds", "Original 12D/R10"],
        strict=True,
    ):
        for j, encoder in enumerate(ENCODERS):
            rows = [
                load(
                    ROOT / "runs" / f"{problem}_{encoder}_joint_seed{s}/validation.json"
                )
                for s in (42, 43, 44)
            ]
            values = np.array([r["validation_unit_nll"] for r in rows])
            ax.errorbar(
                j,
                values.mean(),
                yerr=np.array(
                    [[values.mean() - values.min()], [values.max() - values.mean()]]
                ),
                fmt="D",
                color=COLORS[encoder],
                capsize=4,
            )
            ax.scatter(
                np.full(3, j) + np.array([-0.07, 0, 0.07]),
                values,
                s=18,
                color=COLORS[encoder],
            )
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=["Pooled CNN", "Full vector", "Shape + level"],
            ylabel="Validation NLL (unit-prior measure)",
            title=title,
        )
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Encoder selection uses mean validation score; bars show seed range, not confidence intervals",
        fontsize=11,
    )
    save(fig, "03_encoder_validation")

    groups = [
        ("control2", "joint", "2D control"),
        ("control3", "joint", "3D control"),
        ("full_r10", "joint", "Full R10"),
        ("full_band", "bulk", "Compact bulk"),
        ("full_band", "joint", "Compact joint"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4))
    for offset, seed, marker, color in [
        (-0.18, 42, "o", NAVY),
        (-0.06, 43, "s", ORANGE),
        (0.06, 44, "^", TEAL),
        (0.18, None, "D", PURPLE),
    ]:
        values = []
        for problem, mode, _ in groups:
            enc = selected(problem)
            suffix = f"seed{seed}" if seed else "ensemble"
            row = lookup[f"{problem}_{enc}_{mode}_{suffix}"]
            values.append(max(row["sbc_ks_deviation"]) / row["simultaneous_dkw_95"])
        ax.scatter(
            np.arange(5) + offset,
            values,
            marker=marker,
            color=color,
            label=f"Seed {seed}" if seed else "Equal mixture",
            s=50,
        )
    ax.axhline(1, color=GRAY, ls="--")
    ax.set(
        xticks=range(5),
        xticklabels=[g[2] for g in groups],
        ylabel="Largest rank deviation / simultaneous band",
        title="Fresh final cases: selected encoders, all seeds retained",
    )
    ax.legend(ncol=4, fontsize=9)
    save(fig, "04_fresh_rank_checks")

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    position = 0
    for problem in ("control2", "control3"):
        row = lookup[ensemble_name(problem)]
        for j, _name in enumerate(row["science_names"]):
            ax = axes[position]
            position += 1
            levels = [0.5, 0.68, 0.9, 0.95]
            values = [row["coverage"][str(level)][j] for level in levels]
            ax.plot([50, 95], [50, 95], "--", color=GRAY)
            ax.plot(np.array(levels) * 100, np.array(values) * 100, "o-", color=TEAL)
            ax.set(
                xticks=[50, 68, 90, 95],
                xlabel="Nominal coverage (%)",
                ylabel="Observed coverage (%)",
                title=f"{problem[-1]}D control:\n{['Atmospheric water', 'Temperature', 'Cloud pressure'][j]}",
                ylim=(43, 100),
            )
            ax.tick_params(labelsize=8)
    save(fig, "05_control_interval_coverage")

    for dim in (2, 3):
        problem = f"control{dim}"
        directory = ROOT / "runs" / f"reference_{problem}_case0"
        ref = np.load(directory / "posterior.npz")
        post = np.load(ROOT / "runs" / ensemble_name(problem) / "posterior.npz")
        fine = analysis.physical_values(problem, ref["fine"])
        network = analysis.physical_values(problem, post["sample_unit"][0])
        truth = analysis.physical_values(problem, ref["truth"][None])[0]
        fig, axes = plt.subplots(1, dim, figsize=(5.5 * dim, 3.8), squeeze=False)
        names = lookup[ensemble_name(problem)]["science_names"]
        limits = [(-6, -2), (400, 900), (-4, 0)]
        for j, ax in enumerate(axes[0]):
            bins = np.linspace(*limits[j], 36)
            ax.hist(
                fine[:, j],
                bins=bins,
                density=True,
                histtype="step",
                color=NAVY,
                lw=1.8,
                label="Native-grid reference",
            )
            ax.hist(
                network[:, j],
                bins=bins,
                density=True,
                histtype="step",
                color=TEAL,
                lw=1.5,
                label="Neural seed mixture",
            )
            ax.axvline(truth[j], color=ORANGE, ls="--", label="Simulated truth")
            ax.axhline(
                1 / (limits[j][1] - limits[j][0]),
                color=GRAY,
                ls=":",
                label="Uniform prior",
            )
            ax.set(
                xlabel=names[j], ylabel="Marginal density", title="Fixed final case 0"
            )
            ax.legend(fontsize=7.5)
        ref_record = load(directory / "reference_metrics.json")
        fig.suptitle(
            f"{dim}D control, known nuisance values; grid resolution check: {'met' if ref_record['grid_resolution_pass'] else 'not met'}",
            fontsize=12,
        )
        save(fig, f"0{4 + dim}_controlled_{dim}d_posterior")

    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4))
    for row, dim in enumerate((2, 3)):
        for case in range(3):
            data = np.load(ROOT / "data" / f"ppc{dim}_case{case}.npz")
            low, high = np.quantile(data["replicated"], [0.025, 0.975], axis=0)
            ax = axes[row, case]
            ax.fill_between(
                analysis.study.base.WAVE,
                low,
                high,
                color=TEAL,
                alpha=0.18,
                label="95% predictive interval",
            )
            ax.plot(
                analysis.study.base.WAVE,
                np.median(data["expected"], axis=0),
                color=TEAL,
                label="Median predicted spectrum",
            )
            ax.scatter(
                analysis.study.base.WAVE,
                data["observed"],
                s=8,
                color=GRAY,
                label="Observed synthetic spectrum",
            )
            ax.set(
                xlabel="Wavelength (micrometres)",
                ylabel="Transit depth (ppm)",
                title=f"{dim}D control, fixed case {case}",
            )
            if row == 0 and case == 0:
                ax.legend(fontsize=7)
    save(fig, "08_native_posterior_predictive")

    paired = load(ROOT / "evidence/final_results.json")["paired_band_comparisons"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for j, ax in enumerate(axes):
        for i, row in enumerate(paired):
            mean = row["bulk_minus_joint_mae"][j]
            lo, hi = np.array(row["paired_bootstrap_95"])[:, j]
            ax.errorbar(
                mean,
                i,
                xerr=np.array([[mean - lo], [hi - mean]]),
                fmt="D" if i == 3 else "o",
                color=PURPLE if i == 3 else TEAL,
                capsize=4,
            )
        ax.axvline(0, color=GRAY, ls="--")
        ax.set(
            yticks=range(4),
            yticklabels=[r["fit"].replace("seed", "Seed ") for r in paired],
            xlabel="Bulk MAE minus joint MAE",
            title=["Interior water fraction", "Atmospheric log H2O (dex)"][j],
        )
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", alpha=0.12)
    fig.suptitle(
        "Compact-prior passband experiment: positive favors joint; 95% paired bootstrap intervals",
        fontsize=11,
    )
    save(fig, "09_passband_information_gain")

    full = []
    for problem, mode, _ in groups[2:]:
        enc = selected(problem)
        for suffix in ("seed42", "seed43", "seed44", "ensemble"):
            full.append(lookup[f"{problem}_{enc}_{mode}_{suffix}"])
    values = (
        np.array([r["sbc_ks_deviation"] for r in full])
        / np.array([r["simultaneous_dkw_95"] for r in full])[:, None]
    )
    fig, ax = plt.subplots(figsize=(14, 5.5))
    im = ax.imshow(
        values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(2, float(values.max()))
    )
    for i, j in np.ndindex(values.shape):
        ax.text(
            j,
            i,
            f"{values[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7.5,
            color="white"
            if np.dot(im.cmap(im.norm(values[i, j]))[:3], [0.2126, 0.7152, 0.0722])
            < 0.5
            else NAVY,
        )
    ax.set_yticks(
        range(len(full)),
        [
            r["name"].replace("full_", "").replace("_joint", "").replace("_", " ")
            for r in full
        ],
        fontsize=8,
    )
    ax.set_xticks(
        range(12),
        [s.replace("_", " ") for s in analysis.study.base.TARGET_NAMES],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    ax.set_title(
        "Full-model marginals: rank deviation / simultaneous band; values above 1 flag disagreement"
    )
    fig.colorbar(im, ax=ax, label="Rank-deviation ratio")
    save(fig, "10_full_dimension_rank_map")

    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set(xlim=(0, 15), ylim=(0, 8))
    ax.axis("off")

    def box(x, y, w, h, title, body, color=NAVY):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.12",
                facecolor="white",
                edgecolor=color,
                lw=1.4,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.22,
            title,
            ha="center",
            va="top",
            fontsize=13,
            color=color,
            weight="bold",
        )
        ax.text(
            x + w / 2,
            y + h - 0.65,
            body,
            ha="center",
            va="top",
            fontsize=10,
            linespacing=1.4,
            color=NAVY,
        )

    def arrow(a, b, label=""):
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=GRAY)
        )
        if label:
            ax.text(
                (a[0] + b[0]) / 2,
                (a[1] + b[1]) / 2 + 0.13,
                label,
                ha="center",
                fontsize=9,
            )

    box(
        0.2,
        5.55,
        3.0,
        1.65,
        "Physical prior",
        "Interior, gas mixture, T(P), clouds\nConstrained fractions; known labels\nCompact restriction for band cohort",
    )
    box(
        4.0,
        5.55,
        3.0,
        1.65,
        "Shared radius + pRT",
        "Interior surrogate gives R10\nNative radiative transfer; finite bins",
    )
    box(
        7.8,
        5.55,
        3.0,
        1.65,
        "Synthetic observations",
        "100 noisy transit depths\nFull model: noisy M and Rband",
    )
    box(
        11.6,
        5.55,
        3.0,
        1.65,
        "Separate populations",
        "Train / validation / development\nFresh final tests, not used for tuning",
    )
    arrow((3.35, 6.35), (3.85, 6.35))
    arrow((7.15, 6.35), (7.65, 6.35))
    arrow((10.95, 6.35), (11.45, 6.35))
    box(
        0.2,
        2.7,
        3.0,
        1.9,
        "One observation at inference",
        "M, R, fractional errors\nDepths, uncertainties and wavelength\nControls fix known nuisance values",
    )
    box(
        4.0,
        2.7,
        3.0,
        1.9,
        "Train-only preprocessing",
        "Observation scaling from training rows\nTarget transform only while fitting\nNo hidden truth or absolute-error leak",
    )
    box(
        7.8,
        2.7,
        3.0,
        1.9,
        "Observation encoder",
        "Pooled CNN / complete vector /\ncontinuum plus spectral shape\n128-value conditioning context",
    )
    box(
        11.6,
        2.7,
        3.0,
        1.9,
        "Conditional spline flow",
        "Six coupling transforms\nJoint probability density\nThree seeds and fixed equal mixture",
    )
    arrow((3.35, 3.65), (3.85, 3.65))
    arrow((7.15, 3.65), (7.65, 3.65))
    arrow((10.95, 3.65), (11.45, 3.65))
    arrow((13.1, 5.4), (13.1, 4.75), "fit encoder + flow")
    box(
        6.4,
        0.15,
        8.2,
        1.75,
        "Output and checks",
        "512 joint draws per case: 2D / 3D controls or 12D full coordinates\nDecode interior fractions, gas fractions, temperature, age, opacity and clouds\nCoverage, ranks, joint checks, references and native control PPC\nSimulator-specific checks; physical EOS and full pRT reference remain open",
        TEAL,
    )
    arrow((13.1, 2.55), (13.1, 2.05))
    ax.text(
        0.2,
        0.55,
        "Synthetic labels, not public interior labels.\nThe public spectrum is not a training target.",
        fontsize=11,
        color=GRAY,
    )
    save(fig, "11_model_flowchart")
    audit_path = ROOT / "evidence/training_scaling_audit.json"
    if audit_path.exists():
        audit = load(audit_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        percentages = (
            np.array(
                [
                    audit["mean_depth_over_one_million_ppm"],
                    audit["all_bin_depth_over_one_million_rows"],
                ]
            )
            / audit["training_rows"]
            * 100
        )
        axes[0].bar([0, 1], percentages, color=[ORANGE, NAVY], width=0.5)
        for i, value in enumerate(percentages):
            axes[0].text(i, value + 0.08, f"{value:.2f}%", ha="center", fontsize=12)
        axes[0].set(
            xticks=[0, 1],
            xticklabels=["Mean depth >100%", "Any bin >=100%"],
            ylabel="Original training cases (%)",
            ylim=(0, max(percentages) * 1.35),
            title="Physically impossible training spectra",
        )
        scales = [
            audit["original_depth_scale_min_median_max_ppm"],
            audit["compact_depth_scale_min_median_max_ppm"],
        ]
        for i, (low, median, high) in enumerate(scales):
            axes[1].bar(i, median, color=[ORANGE, TEAL][i], width=0.5)
            axes[1].errorbar(
                i,
                median,
                yerr=np.array([[median - low], [high - median]]),
                color=NAVY,
                capsize=5,
            )
            axes[1].text(i, high * 1.6, f"{median:,.0f} ppm", ha="center", fontsize=11)
        axes[1].set(
            yscale="log",
            xticks=[0, 1],
            xticklabels=["Original full prior", "Compact prior"],
            ylabel="Depth scale (ppm)",
            ylim=(1e2, 3e8),
            title="Extreme cases dominate ordinary scaling",
        )
        fig.suptitle(
            "Training-only audit; medians across wavelength, whiskers show wavelength range, not confidence intervals",
            fontsize=10,
        )
        save(fig, "12_training_scaling_audit")


def write_report(records, physics, reference, predictive, domain):
    counts = {
        problem: sum(r["calibration_pass"] for r in records if r["problem"] == problem)
        for problem in ("control2", "control3", "full_r10", "full_band")
    }
    rows = [
        "# Follow-up results: controlled pRT and joint retrieval",
        "",
        "Roddur Das, 2211091. Executed 27 October 2026.",
        "",
        "## What was tested",
        "",
        "This is a staged native-pRT follow-up, not a claim that the original physical publication model is complete.",
        "",
        "- 33 new matched fits, three encoder designs, three initialization seeds.",
        "- Five predeclared equal-weight seed mixtures. No favorable seed was selected after testing.",
        "- Two- and three-unknown controls have 10k train, 1.5k validation, 1k development and 1.5k fresh final native spectra each.",
        "- Native reference grids: 129 x 129 and 33 x 33 x 17. Resolution checks use every-other-node subsets.",
        "- Original full-R10 fits use 20k train, 3k validation and 2k new final cases. The corrected compact-prior full-band fits use 17,168 train, 2,593 validation and 1,724 fresh final cases. Read COMPACT_PRIOR_AMENDMENT.md.",
        "- Controls and original full-R10 encoders are selected by mean validation NLL. The compact cohort uses a declared complete-vector encoder. The freeze manifest records every selected-state hash before final evaluation.",
        "",
        "## Final diagnostic decisions",
        "",
        f"{sum(r['calibration_pass'] for r in records)}/38 estimates meet the coordinate-space rule. This is a diagnostic decision, not proof of correct joint or physical inference.",
        "",
        "| Estimate | Worst coverage miss (pp) | Max rank deviation | Simultaneous band | Rule | NLL, unit measure | Joint-pair p |",
        "|---|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in records:
        rows.append(
            f"| {r['name']} | {100 * r['maximum_coverage_error']:.2f} | {max(r['sbc_ks_deviation']):.4f} | {r['simultaneous_dkw_95']:.4f} | {'met' if r['calibration_pass'] else 'not met'} | {r['test_nll_unit']:.3f} | {r['joint_classifier']['paired_permutation_pvalue']:.4f} |"
        )
    rows += [
        "",
        "The rule requires coverage misses <=5 pp, every marginal inside its family-wise DKW band, and all eight random-point p-values >=0.05/8. The joint-pair classifier is supplemental, with alpha 0.05/38. Passing ranks alone is not the entire rule. Different problem dimensions and priors should not be ranked by their absolute density scores.",
        "",
        "## Reference resolution and local comparison",
        "",
        "| Problem | Fixed case | Fine/coarse C2ST | Max unit quantile change | Resolution rule | Neural/grid C2ST |",
        "|---|---:|---:|---:|:---:|---:|",
    ]
    for r in reference:
        rows.append(
            f"| {r['problem']} | {r['case']} | {r['resolution_comparison']['c2st']:.3f} | {r['grid_maximum_quantile_change']:.4f} | {'met' if r['grid_resolution_pass'] else 'not met'} | {r['network_vs_grid']['c2st']:.3f} |"
        )
    rows += [
        "",
        "The reference samples a continuous piecewise multilinear density on a finite native pRT grid. It is not exact physical truth. Resolution rules are descriptive safeguards: C2ST <=0.55 and 5/50/95% quantile shifts <=0.02 unit coordinates. Fixed nuisances are known by the controlled design, not silently fixed to truth in a purported full nuisance-marginal retrieval.",
        "",
        "## Native posterior predictive checks",
        "",
        "| Control | Case | Predictive tail | Observed bins within 95% predictive interval | Truth-noise tail |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in predictive:
        rows.append(
            f"| {r['problem']} | {r['case']} | {r['spectral_predictive_tail']:.3f} | {100 * r['observed_bins_in_95_predictive_interval']:.1f}% | {r['known_truth_noise_tail']:.3f} |"
        )
    rows += [
        "",
        "Each check uses 128 native pRT posterior draws and replicated noise. Six fixed cases do not establish population-wide predictive calibration. No full-model pRT PPC is claimed: the twelve-target model does not output mass, and plugging in the unknown true mass would be inappropriate.",
        "",
        "## Recovery and information",
        "",
        "| Selected mixture | Parameter | Posterior MAE | Prior-median MAE | MAE reduction (%) | Median 68% width contraction (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in records:
        if "ensemble" not in r["name"]:
            continue
        for j, name in enumerate(r["science_names"]):
            rows.append(
                f"| {r['name']} | {name} | {r['science_mae'][j]:.4g} | {r['science_prior_mae'][j]:.4g} | {100 * r['science_mae_gain'][j]:.2f} | {100 * r['median_68_contraction'][j]:.2f} |"
            )
    rows += [
        "",
        "## Full passband-radius bulk/joint comparison",
        "",
        "The radius measurement is a separately noisy synthetic photometric radius from a flat effective passband. The six corrected fits use the declared compact-atmosphere prior and complete-vector encoder. The physical restriction is applied identically to train, validation and fresh final data. This is not the original full-R10 prior. The bulk/joint comparison is matched within the compact prior; a comparison to full-R10 changes more than one factor. The interior surrogate remains, not a physical EOS.",
        "",
        "| Fit | Water bulk-minus-joint MAE | 95% paired interval | log H2O bulk-minus-joint MAE (dex) | 95% paired interval |",
        "|---|---:|---|---:|---|",
    ]
    paired = load(ROOT / "evidence/final_results.json")["paired_band_comparisons"]
    for r in paired:
        lo, hi = np.array(r["paired_bootstrap_95"])
        rows.append(
            f"| {r['fit']} | {r['bulk_minus_joint_mae'][0]:.5f} | [{lo[0]:.5f}, {hi[0]:.5f}] | {r['bulk_minus_joint_mae'][1]:.4f} | [{lo[1]:.4f}, {hi[1]:.4f}] |"
        )
    rows += [
        "",
        "Positive values favor joint. Intervals are unadjusted test-case bootstraps; seeds and mixtures share the same final cases and do not measure independent simulation-population variation. The corrected observation problem is not identical to the old R10 problem. Joint spectra add continuum precision as well as spectral shape. Without a continuum-only baseline, a gain cannot be attributed specifically to molecular chemistry. The physical simulator does not impose a common interior/atmosphere water inventory.",
        "",
        "## Physical model findings and limits",
        "",
        physics["structural_result"],
        "",
        "The native finite-difference Jacobian was checked at three fixed physical cases and two step sizes. Its nonleading singular values shrink with step size, consistent with the analytical rank-one observation map. A prior-conditioned water marginal can update without uniquely identifying all four interior/age quantities.",
        "",
        f"Synthetic passband radius offsets from R10: 10/50/90% quantiles {np.array(physics['photometric_radius_fractional_offset_quantiles_10_50_90']).round(4).tolist()}.",
        "",
        "| Boundary check | Maximum native re-anchor difference (ppm) | Analytic re-anchor difference (ppm) |",
        "|---:|---:|---:|",
    ]
    for r in physics["boundary_reanchor"]:
        rows.append(
            f"| {r['case']} | {r['native_reanchor_maximum_depth_change_ppm']:.4f} | {r['analytic_reanchor_maximum_depth_change_ppm']:.4f} |"
        )
    rows += [
        "",
        "Re-anchoring holds the same T(P) profile and mass. Numerical atmospheric consistency does not establish a physically validated interior boundary.",
        "",
        "| Prior population | Rows | Non-positive/nonfinite raw hydrostatic profile | Rows below H2-He CIA range | Excluded rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in domain:
        rows.append(
            f"| {r['population']} | {r['rows']} | {r['hydrostatic_invalid']} | {r['cold_cia']} | {r['excluded_rows']} |"
        )
    rows += [
        "",
        "These flags are retained. A finite pRT output is not sufficient evidence for physical validity: its transmission calculation replaces negative hydrostatic radii internally. A physically restricted prior requires a separate matched training/final experiment. No silent filtering was used to improve calibration.",
        "",
        "## What remains unresolved",
        "",
        "- Pressure-matched EOS/evolution and chemically consistent interior/atmosphere coupling.",
        "- A trusted nuisance-marginal pRT reference for the full model. The earlier analytic reference repeats also remained distinguishable.",
        "- Selected-prior support violations in learned full-model samples, even when coordinate diagnostics are not rejected.",
        "- Real instrument throughput, stellar uncertainties, correlated noise and offsets, variable masks and error patterns.",
        "- Independent training-population repeats. Initialization seeds share a design.",
        "- Sequential proposal training, 200k production and any real K2-18 b composition claim.",
        "",
        "Public observations supplied instrument bins, not supervised interior labels. The controlled prior is deliberately easier than the original full model; reduced-problem success must not be presented as full-model success.",
        "",
        "See PROJECT_RUNDOWN.md, WHAT_TO_SAY.md, EXPERIMENT_PLAN.md, evidence, source and logs for the full account.",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(rows) + "\n")
    audit_path = ROOT / "evidence/training_scaling_audit.json"
    if audit_path.exists():
        audit = load(audit_path)
        with (ROOT / "RESULTS.md").open("a") as f:
            f.write(
                f"\n## Training-only scaling diagnosis and correction\n\n{audit['mean_depth_over_one_million_ppm']}/20,000 original training spectra have mean depths above 100% stellar coverage; {audit['all_bin_depth_over_one_million_rows']} have at least one such bin. Median wavelength-wise standardization scale changes from {audit['original_depth_scale_min_median_max_ppm'][1]:,.0f} ppm in the unrestricted population to {audit['compact_depth_scale_min_median_max_ppm'][1]:,.0f} ppm in the declared compact population. This is a demonstrated conditioning defect, not proof of the sole cause of every earlier calibration failure. The two unfinished unrestricted band runs and all original completed fits are preserved. No final posterior score was used to choose the new restriction. The compact support of learned draws is not fully checked when mass is marginalized; the radius-support diagnostic is only a necessary condition.\n"
            )
    baseline_path = ROOT / "evidence/prior_baselines.json"
    if baseline_path.exists():
        lines = [
            "\n## Observation-independent prior baselines\n",
            "A method returning the prior can meet global rank and coverage rules while learning nothing about an observation. Recovery, conditional-pair checks and local references remain important.\n",
            "| Prior baseline | Cases | Coordinate rule | Worst coverage miss (pp) |",
            "|---|---:|:---:|---:|",
        ]
        for row in load(baseline_path)["records"]:
            lines.append(
                f"| {row['problem']} | {row['n_cases']} | {'met' if row['calibration_pass'] else 'not met'} | {100 * row['maximum_coverage_error']:.2f} |"
            )
        lines.append(
            "\nThe original full-R10 prior baseline does not apply to the compact prior. Compact point-error and width baselines use its own training population; no compact prior-only SBC result is claimed.\n"
        )
        with (ROOT / "RESULTS.md").open("a") as f:
            f.write("\n".join(lines))
    followup = ROOT / "IMPORTANCE_REFERENCE_RESULTS.md"
    if followup.exists():
        with (ROOT / "RESULTS.md").open("a") as f:
            f.write(
                "\n"
                + followup.read_text().replace(
                    "# Native importance-reference follow-up",
                    "## Native importance-reference follow-up",
                    1,
                )
            )
    subgroup_lines = [
        "\n## Exploratory observation-based subgroup checks\n",
        "These checks were declared before final scores, but are not adjusted across every group and model. They are supplementary, not extra primary-model decisions. A global rank/coverage pass does not establish conditional accuracy.\n",
        "| Fixed seed mixture | Grouping observation | Groups meeting rule | Worst group coverage miss (pp) |",
        "|---|---|---:|---:|",
    ]
    for row in records:
        path = ROOT / "runs" / row["name"] / "extra_calibration.json"
        if "ensemble" not in row["name"] or not path.exists():
            continue
        extra = load(path)
        groups = extra["observed_subgroups"]
        subgroup_lines.append(
            f"| {row['name']} | {extra['grouping']} | {sum(g['calibration_pass'] for g in groups)}/4 | {100 * max(g['maximum_coverage_error'] for g in groups):.2f} |"
        )
    with (ROOT / "RESULTS.md").open("a") as f:
        f.write("\n".join(subgroup_lines) + "\n")
    with (ROOT / "reports/run_summary.csv").open("w", newline="") as f:
        fields = [
            "name",
            "problem",
            "encoder",
            "mode",
            "seed",
            "n_cases",
            "test_nll_unit",
            "maximum_coverage_error",
            "calibration_pass",
            "physical_calibration_pass",
            "radius_support_invalid_fraction",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (ROOT / "reports/training_summary.csv").open("w", newline="") as f:
        fields = [
            "name",
            "problem",
            "encoder",
            "mode",
            "seed",
            "best_epoch",
            "epochs",
            "validation_unit_nll",
            "parameters",
            "seconds",
            "training_device",
            "torch_version",
            "training_rows",
            "validation_rows",
            "checkpoint_sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            if "_seed" in row["name"]:
                writer.writerow(load(ROOT / "runs" / row["name"] / "validation.json"))
    with (ROOT / "reports/parameter_calibration.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "coordinate",
                "rank_deviation",
                "simultaneous_band",
                "coverage50",
                "coverage68",
                "coverage90",
                "coverage95",
            ]
        )
        for r in records:
            names = (
                list(analysis.study.base.TARGET_NAMES)
                if r["dimensions"] == 12
                else r["science_names"]
            )
            for j, name in enumerate(names):
                writer.writerow(
                    [
                        r["name"],
                        name,
                        r["sbc_ks_deviation"][j],
                        r["simultaneous_dkw_95"],
                        *[
                            r["coverage"][str(level)][j]
                            for level in (0.5, 0.68, 0.9, 0.95)
                        ],
                    ]
                )
    from coupled_retrieval.data.review_model import PHYSICAL_NAMES

    with (ROOT / "reports/physical_parameter_calibration.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "physical_quantity",
                "rank_deviation",
                "simultaneous_band",
                "coverage50",
                "coverage68",
                "coverage90",
                "coverage95",
            ]
        )
        for row in records:
            path = ROOT / "runs" / row["name"] / "extra_calibration.json"
            if not path.exists():
                continue
            physical = load(path)["physical"]
            if physical is None:
                continue
            for j, name in enumerate(PHYSICAL_NAMES):
                writer.writerow(
                    [
                        row["name"],
                        name,
                        physical["sbc_ks_deviation"][j],
                        physical["simultaneous_dkw_95"],
                        *[
                            physical["coverage"][str(level)][j]
                            for level in (0.5, 0.68, 0.9, 0.95)
                        ],
                    ]
                )
    with (ROOT / "reports/observed_subgroup_checks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "grouping",
                "quartile",
                "lower_observed",
                "upper_observed",
                "cases",
                "maximum_coverage_error",
                "maximum_rank_deviation",
                "simultaneous_band",
                "rule_met",
            ]
        )
        for row in records:
            path = ROOT / "runs" / row["name"] / "extra_calibration.json"
            if not path.exists():
                continue
            extra = load(path)
            for group in extra["observed_subgroups"]:
                writer.writerow(
                    [
                        row["name"],
                        extra["grouping"],
                        group["group"],
                        *group["observed_bounds"],
                        group["n_cases"],
                        group["maximum_coverage_error"],
                        max(group["sbc_ks_deviation"]),
                        group["simultaneous_dkw_95"],
                        group["calibration_pass"],
                    ]
                )
    return counts


def calibration_details(records):
    row = next(r for r in records if r["name"] == ensemble_name("full_band"))
    ranks = np.load(ROOT / "runs" / row["name"] / "posterior.npz")["ranks"]
    names = [
        "Solid iron coordinate",
        "Solid rock coordinate",
        "H/He envelope",
        "H2O / H2He ratio",
        "CO2 / H2He ratio",
        "CH4 / H2He ratio",
        "N2 / H2He ratio",
        "Equilibrium temperature",
        "Age",
        "IR opacity",
        "Opacity ratio",
        "Cloud pressure",
    ]
    grid = np.linspace(0, 1, 2001)
    bound = row["simultaneous_dkw_95"]
    limit = max(0.06, max(row["sbc_ks_deviation"]) * 1.2)
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    for j, ax in enumerate(axes.flat):
        cdf = np.searchsorted(np.sort(ranks[:, j]), grid, side="right") / len(ranks)
        ax.axhspan(-bound, bound, color="#E2E8F0")
        ax.axhline(0, color=GRAY, lw=0.7)
        ax.plot(grid, cdf - grid, color=TEAL, lw=1.2)
        ax.text(
            0.04,
            0.9,
            f"KS = {row['sbc_ks_deviation'][j]:.4f}",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set(
            title=names[j],
            xlabel="Randomized rank",
            ylabel="ECDF minus uniform",
            ylim=(-limit, limit),
            xlim=(0, 1),
        )
        ax.tick_params(labelsize=8)
    fig.suptitle(
        f"Compact joint seed mixture: {row['n_cases']:,} fresh cases; shaded simultaneous rank band +/-{bound:.4f}\nCoverage, random-point checks and physical-output diagnostics remain separate checks",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(
        ROOT / "Full_Model_Calibration_Details.pdf",
        metadata={"CreationDate": datetime.now(UTC)},
    )
    fig.savefig(ROOT / "preview/full_model_rank_residuals.png", dpi=180)
    plt.close(fig)


def presentation(records, counts, reference):
    """Six sections follow the supplied Presentation 3 template."""
    lookup = {r["name"]: r for r in records}
    notes = []
    pdf = PdfPages(
        ROOT / "Presentation_3_Revised.pdf",
        metadata={"CreationDate": datetime.now(UTC)},
    )

    def page(title, lines, image=None, explanation=""):
        number = len(notes) + 1
        fig = plt.figure(figsize=(16, 9), facecolor="white")
        fig.text(0.055, 0.91, title, fontsize=26, weight="bold", color=NAVY)
        fig.text(
            0.055,
            0.955,
            "COUPLED INTERIOR AND ATMOSPHERE RETRIEVAL",
            fontsize=10,
            color=TEAL,
        )
        y = 0.82
        for line in lines:
            wrapped = textwrap.wrap(line, width=100)
            for fragment in wrapped:
                fig.text(0.065, y, fragment, fontsize=17, color=NAVY)
                y -= 0.042
            y -= 0.022
        if image:
            ax = fig.add_axes([0.055, 0.11, 0.89, min(0.46, y - 0.13)])
            ax.imshow(plt.imread(ROOT / "figures" / f"{image}.png"))
            ax.axis("off")
        fig.text(
            0.055,
            0.045,
            "Roddur Das | 2211091 | CS460/660 Machine Learning | 27 October 2026",
            fontsize=10,
            color=GRAY,
        )
        fig.text(0.94, 0.045, f"{number}/6", fontsize=10, ha="right", color=GRAY)
        pdf.savefig(fig)
        fig.savefig(ROOT / "preview" / f"slide_{number:02d}.png", dpi=110)
        plt.close(fig)
        notes.append(f"## Slide {number}: {title}\n\n{explanation}\n")

    page(
        "Base papers and problem setup",
        [
            "Roddur Das | Roll 2211091 | Machine Learning course project",
            "Vasist et al. (2023): atmospheric neural posterior estimation with pRT.",
            "Baumeister and Tosi (2023): ExoMDN for interior composition.",
            "Question: what can mass, radius and a transmission spectrum tell us together?",
            "Why ML: reuse a posterior approximation across observations, then test its calibration.",
            "Algorithms: CNN / vector MLP encoders and a six-transform conditional spline flow.",
            "Input: noisy mass and radius, 100 binned transit depths and a declared error model.",
            "Output: a joint posterior, represented by 512 draws, rather than one composition estimate.",
            "Training uses synthetic labels. Public-data check: K2-18 b, CDS J/AJ/170/257, 167 bins; no known interior labels.",
        ],
        explanation="Start with your name and course. The two papers solve complementary pieces: atmospheric retrieval and interior inference. Our project asks what happens when we connect the pieces and test the resulting uncertainty estimates. ML is useful because a trained conditional density model can be reused across many observations. It does not remove physical ambiguity or guarantee correct inference. Explain that no public dataset provides known exoplanet interiors. We simulate labelled training pairs; a public spectrum supplies an instrument-bin test. This is a methods study, not a measured composition claim for a named planet.",
    )
    page(
        "Research question and work completed",
        [
            "6-12 Oct target: integrate instrument bins and a shared pressure/radius boundary.",
            "13-19 Oct target: matched reference inference and simulation-based calibration.",
            "20-25 Oct target: bulk/joint comparisons and pRT learning curves.",
            "Timeline targets are shown above. Review experiments were executed on 26-27 Oct.",
            "Follow-up: 2D retrieval, unknown-cloud control, three encoders and compact-prior bulk/joint fits.",
            "33 new fits, three seeds, five fixed seed mixtures. Model selection precedes fresh final tests.",
        ],
        explanation="Describe the original timeline honestly as planned milestones. The archive records what was executed during the review, including failures. The follow-up separates a small retrieval we can check numerically from the difficult full problem. Two controlled targets are atmospheric log water abundance and temperature. The third is cloud pressure. We then compare pooled CNN, complete spectrum and continuum-plus-shape encoders with the same flow head. The full-model follow-up changes the radius observation to a synthetic photometric passband radius. No final test case was used for model selection.",
    )
    page(
        "Previous results and the main lesson",
        [
            "Earlier review: 25,000 native pRT cases, 21 fits. All pRT models failed the coordinate rule.",
            "Four interior/age coordinates enter observations through one R10: three local null directions.",
            "Training audit: 478/20,000 mean depths exceed 100%; the spectral scale reached 28 million ppm.",
            "Original results are retained. A declared compact prior corrects this scaling defect, not the entire physical model.",
        ],
        "12_training_scaling_audit",
        "There are two distinct findings. First, four interior and age coordinates reach observations through one radius, leaving three local null directions. The supporting singular-value plot is in the figure book. This limits unique recovery but does not excuse failed calibration. Second, the training-only audit found impossible depths above 100% coverage. Those extreme spectra dominated standardization. The chart shows the count and the scale change after the compact-prior restriction. That restriction was declared before any fresh posterior score, applied to every partition, and the original fits were preserved. It is a narrower experiment, not a validation of the full EOS or proof of the sole cause of earlier failures.",
    )
    c2 = lookup[ensemble_name("control2")]
    c3 = lookup[ensemble_name("control3")]
    nref = sum(r["grid_resolution_pass"] for r in reference)
    importance_path = ROOT / "evidence/importance_reference_checks.json"
    importance = load(importance_path) if importance_path.exists() else None
    reference_line = f"Finite-grid resolution checks: {nref}/6 met the rule. Known nuisances are fixed by design."
    if importance:
        stable = sum(r["stability_rule_met"] for r in importance["records"])
        reference_line = f"Grid resolution: {nref}/6 met. Native importance follow-up: {stable}/4 stable fixed-case checks."
    page(
        "Controlled pRT results",
        [
            f"Global rule, 1,500 fresh cases/control: 2D {'met' if c2['calibration_pass'] else 'not met'}; 3D {'met' if c3['calibration_pass'] else 'not met'}.",
            f"3D mean errors: {c3['science_mae'][0]:.2f} dex water, {c3['science_mae'][1]:.2f} K temperature, {c3['science_mae'][2]:.2f} dex cloud pressure.",
            reference_line,
            "Exploratory 3D observed-depth quartile checks flag discrepancies in 3/4 groups.",
        ],
        "06_controlled_2d_posterior",
        "Explain the actual decisions printed on the slide, including any failure. The plot compares the selected neural mixture with the finite-grid reference at final case zero, chosen before inspecting outcomes. Show the simulated truth and the prior line. Marginal visual agreement alone does not establish joint agreement. The coordinate rule includes rank bands, interval coverage and random-point checks. The grid reference is a finite numerical approximation, and its resolution check can fail. Controls have known mass, reference radius and other nuisance values; they are deliberately easier than the full retrieval. The report contains every encoder and seed, not just the selected mixture. Broad prior-like predictions can look calibrated, so compare recovery and contraction as well.",
    )
    band = lookup[ensemble_name("full_band")]
    page(
        "Full-model update and bulk/joint comparison",
        [
            "Compact-prior bulk/joint fits use the same MLP and a synthetic passband radius.",
            "Positive error reduction favors joint; bars show 95% paired bootstrap intervals.",
            "Compact cohort: 17,168 training, 2,593 validation and 1,724 fresh final cases.",
            f"Joint ranks: max deviation {max(band['sbc_ks_deviation']):.4f}, band {band['simultaneous_dkw_95']:.4f}. Rule {'met' if band['calibration_pass'] else 'not met'}.",
        ],
        "09_passband_information_gain",
        "The encoder comparison tests whether pooling discarded useful spectral information. Selection uses mean validation negative log density over three seeds. Lower is better within the same problem; absolute scores across dimensions should not be compared. The updated scalar radius is derived by averaging transit depth through a flat passband and taking the square root, then adding an independent synthetic photometric error. This makes the observation definition consistent, but does not validate the interior EOS. The detailed report includes paired bulk-versus-joint error intervals and physical-support checks. Do not claim a gain when its paired interval includes zero.",
    )
    page(
        "Limitations, conclusions and next steps",
        [
            "Defensible result: a tested workflow, a structural identifiability diagnosis and controlled pRT comparisons.",
            "Still open: pressure-matched EOS/evolution, a trusted full pRT reference and validity beyond the compact regime.",
            "Fixed synthetic errors and passbands do not represent all real instruments or stellar uncertainties.",
            "Next: improve the physical coupling, add independent interior constraints and test new matched populations.",
            "Feedback requested: focus the final course scope on the controlled benchmark; report the full model as an unresolved extension.",
        ],
        explanation="End with the strongest verified claims rather than an inflated claim of planet composition. Say: I tested where the inference works and where it fails, and found an information bottleneck in the physical model. If a controlled model passes, call that simulator-specific evidence. If it fails, state that it is not ready for scientific retrieval and point to the retained diagnostics. Ask whether the final course scope can focus on a controlled, reproducible comparison while treating the physically complete coupled model as future work. The next physical change requires a new matched population, not deleting inconvenient final cases.",
    )
    pdf.close()
    notes.append(
        "## A global calibration pass is not the whole result\n\nThe 3D fixed seed mixture meets the global coordinate rule, but three of four observed-mean-depth quartile checks flag discrepancies. These subgroup checks are supplementary and not adjusted across every group and model. They should not be treated as four independent definitive hypothesis decisions. They do show why a global pass alone is insufficient grounds for advertising reliable conditional retrieval. The local native-reference follow-up adds a different check; one reference remains unstable. All primary scores and all flags remain reported.\n"
    )
    notes.append(
        "## Concrete next ML step\n\nUse the reserved development population for conditional calibration diagnostics and procedure selection. Any subsequent correction or model change must be tested on a newly generated independent final population. Including mass in the full posterior would allow genuine full native predictive checks, rather than substituting unknown true mass. EOS/evolution and independent interior constraints remain separate physical work. These are next steps, not completed claims.\n"
    )
    if importance:
        notes.append(
            f"## Native importance-reference follow-up\n\nThe 3D finite grids were too coarse. Their failures remain recorded. The follow-up recomputed 8,192 additional native spectra at fixed importance proposals, including a 2D sanity case and all three 3D cases. Two independent 1,024-proposal runs per case used the frozen neural mixture plus the finite-grid density as a proposal. Native likelihood weights correct that proposal. {sum(r['stability_rule_met'] for r in importance['records'])}/4 cases met the predeclared ESS, largest-weight and repeat-quantile stability checks. These checks do not certify absence of missed modes or a full nuisance-marginal physical reference. No model, calibration gate or original grid result changed. See IMPORTANCE_REFERENCE_RESULTS.md and Importance_Reference_Checks.pdf.\n"
        )
    notes.append(
        "## Which population does the revised full-model result describe?\n\nThe compact passband cohort has 17,168 training, 2,593 validation and 1,724 fresh final cases. Its physical restriction was declared before final posterior evaluation and applied identically to every partition. It uses a fixed complete-vector encoder. It differs from the old full-R10 problem in prior, radius definition and encoder, so their difference cannot isolate one factor. Only the bulk/joint pair within the compact cohort is matched. The original 27 completed fits are retained, along with the two interrupted unrestricted passband attempts. See COMPACT_PRIOR_AMENDMENT.md.\n"
    )
    notes.append(
        "## Do degeneracies explain a failed calibration test?\n\nNot by themselves. Non-identifiability limits how narrowly the data can determine physical quantities. A correct broad posterior can still be calibrated. Failed SBC instead means the learned uncertainty does not faithfully match the simulator under the tested diagnostic. Keep the inference failure and the physical information limit separate.\n"
    )
    notes.append(
        "## Does a joint gain prove chemical information about the interior?\n\nNo. The transmission spectrum also measures its overall transit level, which can improve the effective radius constraint. This comparison has no continuum-only baseline. A bulk-minus-joint gain therefore combines continuum precision and spectral shape; it is not a clean measurement of chemistry's contribution. Atmospheric water and interior water are not tied by a shared inventory in this simulator.\n"
    )
    notes.append(
        "## How could the structural limitation be improved?\n\nMore simulated examples or a larger encoder cannot remove the rank-one interior map. Independent interior-sensitive constraints, or a justified physical relation reducing the number of free quantities, would be needed. ExoMDN discusses a fluid Love-number measurement as one possible extra constraint. We have not added that observable or implemented an EOS/evolution solver. A physical restriction must be declared and evaluated on a new matched population, not imposed after seeing final cases.\n\nReference: [Baumeister and Tosi (2023)](https://arxiv.org/abs/2306.09002).\n"
    )
    note_header = "# Presentation explanation notes\n\nRoddur Das, 2211091. Six slides follow the supplied Presentation 3 template. Aim for 7-9 minutes. Read RESULTS.md for the complete measured tables.\n\n"
    notes += [
        "## Questions you may be asked\n\n**Why ML?** It amortizes a conditional posterior across repeated observations. This project measures whether that approximation is trustworthy, rather than assuming that speed implies accuracy.\n\n**Which public training dataset?** None with known interiors. Training labels are synthetic. Public CDS bins were used for an observation-operator integration check.\n\n**Did pRT fail?** Native spectra were produced. Statistical calibration and physical validity are separate questions. Some prior profiles are outside the hydrostatic domain; this is not proof that every neural failure comes from pRT.\n\n**Is the project publishable?** Not as a validated full planet-retrieval method yet. The controlled benchmark and structural diagnosis are useful evidence, but require broader validation for publication.\n\n**What if calibration fails?** Say: I cannot use these posteriors as reliable scientific uncertainties. I retained the failures, narrowed the test problem, and identified the next physical and numerical checks.\n\n**Why not just return the prior?** A prior-only method can be calibrated in a prior-predictive experiment while learning nothing. We also measure error reduction, interval contraction, reference agreement and native predictive behavior.\n"
    ]
    (ROOT / "WHAT_TO_SAY.md").write_text(note_header + "\n".join(notes))
    with (ROOT / "WHAT_TO_SAY.md").open("a") as f:
        f.write(
            "\n## Explain calibration in plain language\n\nAcross many simulated planets, a 68% credible interval should contain the known true value about 68% of the time, not 100%. The truth's rank among posterior draws should also be uniform. We check both coverage and ranks, plus additional joint checks. A better held-out density score or lower point-prediction error does not guarantee that the reported uncertainty is calibrated.\n"
        )
    worst_parameter = analysis.study.base.TARGET_NAMES[
        int(np.argmax(band["sbc_ks_deviation"]))
    ]
    brief = f"""# Instructor brief

Roddur Das, 2211091. Machine Learning course project.

I built a simulator-based joint retrieval workflow and then tested whether its
uncertainty estimates could be trusted. The earlier pRT pilot failed the
coordinate calibration rule, so I did not treat it as a validated retrieval.

The new study separates controlled retrieval from the full model. With 1,500
fresh cases per control, the selected 2D seed mixture {"met" if c2["calibration_pass"] else "did not meet"}
the coordinate rule, and the 3D mixture {"met" if c3["calibration_pass"] else "did not meet"} it.
Their worst interval-coverage misses were {100 * c2["maximum_coverage_error"]:.2f}
and {100 * c3["maximum_coverage_error"]:.2f} percentage points. The numerical
grid-resolution rule was met in {nref}/6 fixed control comparisons. Joint
classifiers, recovery and predictive behavior are additional checks in RESULTS.md;
passing the coordinate rule alone is not full validation.

For the 3D mixture, three of four observation-based quartile checks flag
discrepancies. These supplementary checks are exploratory, not adjusted across
all groups. The local reference follow-up also retains an unstable case.
I therefore describe the global rule as met, not the entire method as validated.

The full passband-radius joint mixture {"met" if band["calibration_pass"] else "did not meet"} the
coordinate rule on {band["n_cases"]:,} fresh compact-prior cases. Its decoded physical-output rule was
{"met" if band["physical_calibration_pass"] else "not met"}. The necessary
selected-prior support check flagged {100 * band.get("radius_support_invalid_fraction", 0):.3f}%
of the sampled physical draws checked. I do not claim a trusted full pRT
nuisance-marginal posterior or a measured composition for a named planet.

The largest coordinate-rank deviation is {max(band["sbc_ks_deviation"]):.4f},
against a simultaneous limit of {band["simultaneous_dkw_95"]:.4f}, in
{worst_parameter}. The worst coverage miss is
{100 * band["maximum_coverage_error"]:.2f} percentage points. This is a measured
remaining discrepancy, not evidence that every prediction is useless.

The compact joint mixture's posterior-median errors are
{band["science_mae"][0]:.4f} in interior water mass fraction and
{band["science_mae"][1]:.3f} dex in atmospheric log water abundance.
The corresponding prior-median errors are {band["science_prior_mae"][0]:.4f}
and {band["science_prior_mae"][1]:.3f} dex. Point-prediction improvements do
not make a failed uncertainty diagnostic acceptable.

Before opening final posteriors, I restricted the six passband fits to the
declared compact-atmosphere prior. This retains 17,168 training, 2,593
validation and 1,724 fresh final cases under the same physical rule. It fixes
the demonstrated extreme-spectrum scaling defect, not the complete physics.
The original 27 fits remain unfiltered. Two unfinished unrestricted band
attempts were preserved and replaced, not reported as completed successes.

The strongest physical finding is a structural bottleneck: four interior/age
coordinates affect all these observations through one radius. This leaves
three local null directions. More network capacity cannot create the missing
information. A prior-conditioned water marginal can still update.
This does not excuse failed calibration: a correct broad posterior should
still be calibrated. Physical ambiguity and inference error are distinct.

The physical prior also needs revision: 578 of the old 25,000 cases have
nonpositive/nonfinite raw hydrostatic profiles. These were flagged and kept,
not deleted to improve a test score. A finite spectrum is not physical validation.

My proposed final course scope is the controlled, reproducible benchmark and
the failure diagnosis. The physically complete coupled model remains an
extension requiring a valid-domain prior, EOS/evolution work and independent
interior constraints. I have retained all runs, failures, data, code and caveats.
"""
    (ROOT / "INSTRUCTOR_BRIEF.md").write_text(brief)


def documentation(records):
    stamp = datetime.now(UTC).isoformat()
    text = f"""# Complete project rundown and follow-up

Roddur Das, roll 2211091. CS460/660 Machine Learning, NISER.
Built {stamp}. Deadline: 27 October 2026, 10 pm India time.

## Read this first

This folder records a new follow-up to the sealed review study. It does not
replace or rewrite the earlier results. RESULTS.md contains the measured
decisions for all 33 individual fits and five predeclared seed mixtures.
WHAT_TO_SAY.md explains each slide and gives honest answers if checks fail.

## What changed today

1. Audited the observation map. Four interior/age coordinates reach the
observations only through R10, so three local directions cannot be identified.
Verified the rank-one structure using native finite differences at three cases.
2. Checked a common atmospheric boundary by re-anchoring the same T(P) and
mass from 10 bar to 1 bar. Small depth differences establish numerical
atmospheric consistency only, not EOS correctness.
3. Flagged raw hydrostatic profiles before pRT's internal radius replacement.
Retained every case. Physical-domain flags are not a post-test exclusion rule.
4. Generated 14k direct native spectra for each controlled problem, plus 3k
new full-prior cases. Generated 129x129 and 33x33x17 native reference grids.
The grid is used for reference quadrature only, never as training spectra.
5. Compared pooled CNN, full-vector and continuum-plus-shape encoders. All
have the same six-transform conditional spline flow, 128 context values,
three seeds, optimizer, training design and train-only preprocessing.
6. Selected encoders using mean validation density score across all seeds.
Frozen weights and selections before opening fresh final tests. No seed
was selected by its final score. The five mixtures have equal seed weights.
7. Replaced the full-model scalar R10 observation with a separately noisy
synthetic passband radius. This is an observation correction, not a new EOS.
8. Evaluated marginal ranks, four coverage levels, random points, paired
joint classifiers, physical output calibration/support and recovery error.
Compared numerical reference resolution and native control predictive checks.

## Inputs, outputs and exact populations

Full observation: noisy mass, noisy radius, declared fractional precisions,
100 transit depths, fixed known uncertainties and wavelength bins. Targets
are 12 unit coordinates, correlated by prior selection; mass remains marginalized. The
old full data provide 20k training and 3k validation cases only. New full data
provide 1k development and 2k final cases. No old final case is called fresh.

Before any new final posterior test, a training-only audit found 478/20,000
mean depths above 100% stellar coverage and 529 rows with an impossible bin.
These extreme spectra inflated the median standardization scale to 28 million
ppm. COMPACT_PRIOR_AMENDMENT.md records the resulting correction. The old
27 completed fits remain unchanged. Two unfinished unrestricted band runs
were interrupted and preserved. The six replacement band fits use a compact
prior: finite positive raw hydrostatic radii, extent <=2*R10, no layer colder
than 200 K, and finite noiseless depths strictly between 0 and 1e6 ppm.
Train, validation and fresh final data use exactly the same restriction.
Counts are 17,168 train, 2,593 validation, 851 development and 1,724 final.
The spectral scale becomes about 1,719 ppm. The encoder is fixed to the
complete vector by design. Comparing compact band to original R10 changes
prior, observation definition and encoder; it is not an isolated ablation.
Only bulk/joint within the compact population is a matched comparison.
This narrower domain is not proof of EOS/evolution or escape validity.

Controls fix mass, R10, stellar radius, other gases and thermal nuisance
settings by experimental design. Targets: log10 water abundance [-6,-2],
equilibrium temperature [400,900] K, and optionally log10 cloud pressure
[-4,0] bar. Each has 10k train / 1.5k validation / 1k development / 1.5k final.
The development partition is reserved; it was not needed for model selection.
Each final estimate has 512 joint posterior draws per observation.

The public spectrum is not supervised interior truth. Labels and uncertainty
checks come from prior-predictive simulations. All noise is synthetic and
independent under the declared model; all bins are valid in this experiment.

## Reference, calibration and interpretation

Read EXPERIMENT_PLAN.md for frozen seeds, rules and hardware amendment.
The coordinate decision requires <=5 percentage point coverage error, all
marginal ranks inside the family-wise DKW band, and eight random-point
p-values >=0.05/8. The supplemental paired classifier uses alpha 0.05/38.
These checks are not a mathematical proof of correct joint posteriors.
Physical support is checked separately because unit-cube support alone does
not enforce the full selected prior. Prior-only calibration baselines explain
why broad intervals are not evidence that data were informative.

Fine and coarse finite-grid posteriors are compared at three predeclared final
cases per control. Continuous samples use multilinear density interpolation
with the correct cell volumes. The reference-resolution rule is C2ST <=0.55
and maximum 5/50/95 percent quantile shift <=0.02 in unit coordinates. Failed
resolution checks remain visible and limit conclusions about neural error.
Six native predictive checks use 128 draws each. They are illustrative, not
a substitute for population calibration. No full-model native PPC is claimed.

## Compute, failures and reproducibility

Eight native workers ran alongside at most two training jobs, using ten CPU
slots. Neural fits used an isolated CUDA environment on the available RTX
A6000. The original CPU environment and unrelated user jobs were left intact.
CPU engineering timings were moved into evidence/engineering_cpu_runs and
excluded from scientific counts. The hardware amendment was recorded before
final tests. CUDA/CPU log-density parity, gradients and sampling were checked.
TF32 and mixed precision were disabled; all scientific comparisons use the
same GPU protocol. No final outcome was used to change epochs or gates.

All native failures would be recorded and stop assembly; no failed row is
silently dropped. Logs include setup issues and stopped CPU engineering jobs.
Reproduction depends on the pinned local pRT opacity files and the old input
population. The portable archive is a presentation/report/source bundle, not
a standalone copy of large opacity files or every model checkpoint.

## Remaining caveats

Non-identifiability limits unique recovery; it does not make correct posterior
calibration impossible. A failed diagnostic is not excused by the degeneracy.

- The full interior radius law is a surrogate, not pressure-matched EOS/evolution.
- Water/rock/envelope/age ambiguity is structural in the present simulator.
- The original selected prior contains hydrostatic-domain and cold-CIA flags.
- The radius passband is flat and synthetic, with independently noisy photometry.
- Full pRT nuisance-marginal ground truth is still unavailable.
- A controlled success does not certify the twelve-dimensional model.
- Seeds share a simulation design; they are not independent population repeats.
- No 200k sequential production or named-planet composition result is claimed.

## Sources and foundations

- Vasist et al. (2023): https://arxiv.org/abs/2301.06575
- Baumeister and Tosi (2023): https://arxiv.org/abs/2306.09002
- pRT documentation: https://petitradtrans.readthedocs.io/en/latest/content/notebooks/getting_started.html
- SBI workflow: https://sbi.readthedocs.io/en/stable/tutorials/01_Bayesian_workflow.html
- Software versions, checkpoint freezes and opacity hashes: evidence/.

## Historical project record

The following is the earlier sealed project rundown, included verbatim as a
historical snapshot. Its results describe the earlier study, not today's fits.

"""
    followup = ROOT / "IMPORTANCE_REFERENCE_RESULTS.md"
    if followup.exists():
        text = text.replace(
            "## Historical project record",
            "## Native importance-reference follow-up\n\n"
            + followup.read_text()
            + "\n\n## Historical project record",
        )
    text += (OLD / "PROJECT_RUNDOWN.md").read_text()
    (ROOT / "PROJECT_RUNDOWN.md").write_text(text)
    (ROOT / "START_HERE.md").write_text(
        "# Presentation 3 follow-up\n\nOpen Presentation_3_Revised.pdf. Read WHAT_TO_SAY.md to explain it.\n\nRESULTS.md has every measured decision; PROJECT_RUNDOWN.md covers the complete history and caveats. The figures folder contains vector PDF and high-resolution PNG plots. reports contains machine-readable results. data, runs, logs and evidence retain the actual work.\n\nThis is a staged methods study. A controlled success does not validate the full physical model. Final build and review status is in evidence/finalization_status.json.\n"
    )
    with (ROOT / "START_HERE.md").open("a") as f:
        f.write(
            "\n## Quick preparation\n\n1. Read INSTRUCTOR_BRIEF.md for the main findings and caveats.\n2. Open Presentation_3_Revised.pdf.\n3. Rehearse the six slide sections in WHAT_TO_SAY.md.\n4. Keep Calibration_Study_Figures.pdf and Full_Model_Calibration_Details.pdf as supporting figures.\n\nMODEL_FLOW_EXPLAINED.md explains the input/output path. COMPACT_PRIOR_AMENDMENT.md records the physical-domain correction.\n"
        )
        if (ROOT / "IMPORTANCE_REFERENCE_RESULTS.md").exists():
            f.write(
                "\nThe post-grid native check is in IMPORTANCE_REFERENCE_RESULTS.md and Importance_Reference_Checks.pdf. It changes no trained model or primary calibration score.\n"
            )
    source = ROOT / "source"
    source.mkdir(exist_ok=True)
    previous = ROOT / "evidence/previous_review"
    previous.mkdir(exist_ok=True)
    for name in (
        "RESULTS.md",
        "EXPERIMENT_PLAN.md",
        "Presentation_3.pdf",
        "Calibration_Study_Figures.pdf",
        "SHA256SUMS.txt",
    ):
        shutil.copy2(OLD / name, previous / name)
    shutil.copytree(OLD / "evidence/inputs", previous / "inputs", dirs_exist_ok=True)
    shutil.copytree(OLD / "reports", previous / "reports", dirs_exist_ok=True)
    for folder in ("scripts", "coupled_retrieval", "tests", "configs"):
        if (REPO / folder).exists():
            shutil.copytree(
                REPO / folder,
                source / folder,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )
    for pattern in ("*requirements*", "*environment*", "pyproject.toml", "README.md"):
        for path in REPO.glob(pattern):
            if path.is_file():
                shutil.copy2(path, source / path.name)
    script = """#!/usr/bin/env bash
set -euo pipefail
cd /home/roddur/mlwork1/coupled_retrieval
CPU_PYTHON=/home/roddur/miniconda3/envs/SBI/bin/python
GPU_PYTHON=/home/roddur/mlwork1/rescue_gpu_env/bin/python
# Existing pinned pRT opacities and old full-prior data are required.
# Inspect EXPERIMENT_PLAN.md and evidence/*freeze* before starting new runs.
"$CPU_PYTHON" -m pytest -q
"$CPU_PYTHON" scripts/rescue_experiments.py prepare
"$CPU_PYTHON" scripts/rescue_experiments.py generate --workers 8
TASK_OUTPUT="${COUPLED_RESCUE_OUTPUT:-/home/roddur/mlwork1/presentation3_followup_2026-10-27}"
if [[ ! -f "$TASK_OUTPUT/data/compact_original.npz" ]]; then
  "$CPU_PYTHON" scripts/prepare_compact_domain.py
fi
# PID 0 indicates generation already completed; its manifest is required.
COUPLED_RESCUE_DEVICE=cuda "$GPU_PYTHON" scripts/run_rescue_queue.py --generation-pid 0
"$CPU_PYTHON" scripts/finalize_rescue.py
COUPLED_RESCUE_DEVICE=cpu "$CPU_PYTHON" scripts/native_importance_reference.py
"$CPU_PYTHON" scripts/build_rescue_delivery.py
"""
    (ROOT / "REPRODUCE.sh").write_text(script)
    # This snapshot has no secrets or environment-variable dump.
    for args, name in [
        (["git", "status", "--short"], "git_status.txt"),
        (["git", "diff", "--stat"], "git_diff_stat.txt"),
    ]:
        result = subprocess.run(args, cwd=REPO, capture_output=True, text=True)
        (ROOT / "evidence" / name).write_text(result.stdout + result.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    for folder in ("figures", "reports", "preview", "source"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    records = load(ROOT / "evidence/final_results.json")["records"]
    if len(records) != 38:
        raise RuntimeError("Expected all 33 fits and five mixtures")
    physics = load(ROOT / "evidence/physics_audit.json")
    reference = load(ROOT / "evidence/reference_checks.json")["records"]
    predictive = load(ROOT / "evidence/native_posterior_predictive.json")["records"]
    domain = load(ROOT / "evidence/domain_audit.json")["records"]
    figures(records, physics, reference, predictive)
    calibration_details(records)
    counts = write_report(records, physics, reference, predictive, domain)
    presentation(records, counts, reference)
    documentation(records)
    with PdfPages(ROOT / "Calibration_Study_Figures.pdf") as book:
        for path in sorted((ROOT / "figures").glob("*.png")):
            fig, ax = plt.subplots(figsize=(16, 9))
            ax.imshow(plt.imread(path))
            ax.axis("off")
            book.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(
        json.dumps(
            dict(status="built", estimates=len(records), counts=counts), indent=2
        )
    )


if __name__ == "__main__":
    main()
