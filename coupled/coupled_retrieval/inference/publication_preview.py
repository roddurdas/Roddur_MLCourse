"""Publication-style, claim-aware previews for the analytic PoC artifacts.

The figures in this module are deliberately labeled as synthetic proof-of-
concept diagnostics.  They are useful for assessing presentation choices and
statistical behavior, but they are not evidence of astrophysical validity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy import stats

from coupled_retrieval.data.public_data import load_cds_fig4
from coupled_retrieval.reproducibility import (
    git_hash,
    sha256_file,
    write_json_atomic,
)
from coupled_retrieval.validation.coverage_tests import (
    expected_coverage_probability,
    simulation_based_calibration,
)

TARGET_LABELS = (r"$f_{\mathrm{water}}$", r"$\log_{10} X_{\mathrm{H_2O}}$")
TARGET_COLORS = ("#0072B2", "#D55E00")
TARGET_MARKERS = ("o", "s")
SUPPORT_BOUNDS = np.asarray(((0.0, 1.0), (-6.0, -1.0)), dtype=float)
DEFAULT_ANCHORS = np.asarray(
    ((0.2, -5.0), (0.2, -2.0), (0.8, -5.0), (0.8, -2.0)),
    dtype=float,
)

PUBLICATION_STYLE: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ("STIXGeneral", "DejaVu Serif"),
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "lines.linewidth": 1.25,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


@dataclass(frozen=True)
class RunArtifacts:
    """One immutable held-out prediction artifact and its provenance."""

    directory: Path
    seed: int
    simulation_id: np.ndarray
    truth: np.ndarray
    posterior_samples: np.ndarray
    gate: dict[str, Any]
    dataset_sha256: str
    git_commit: str

    @property
    def n_test_cases(self) -> int:
        """Number of held-out simulation-observation pairs."""

        return int(self.truth.shape[0])


@dataclass(frozen=True)
class SelectedCase:
    """A case selected by distance to a fixed truth-space anchor."""

    row: int
    simulation_id: int
    anchor: tuple[float, float]
    normalized_distance: float


def load_run_artifacts(directory: str | Path) -> RunArtifacts:
    """Load and cross-check one leakage-free PoC output directory."""

    run_directory = Path(directory).resolve()
    metrics_path = run_directory / "gate_metrics.json"
    manifest_path = run_directory / "dataset.manifest.json"
    samples_path = run_directory / "test_posterior_samples.npz"
    for path in (metrics_path, manifest_path, samples_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required plotting input is missing: {path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_digest = str(metrics["dataset_sha256"])
    if dataset_digest != str(manifest["archive_sha256"]):
        raise ValueError(f"Dataset hash disagreement in {run_directory}.")
    if manifest.get("schema_version") != "1.1":
        raise ValueError(
            f"Only leakage-free dataset schema 1.1 is accepted, got "
            f"{manifest.get('schema_version')!r} in {run_directory}."
        )
    if manifest.get("target_names") != ["f_water", "log_X_H2O"]:
        raise ValueError(f"Unexpected targets in {run_directory}.")

    with np.load(samples_path, allow_pickle=False) as archive:
        simulation_id = np.asarray(archive["simulation_id"], dtype=np.int64)
        truth = np.asarray(archive["truth"], dtype=np.float64)
        samples = np.asarray(archive["posterior_samples"], dtype=np.float64)
    if samples.ndim != 3 or truth.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError(f"Invalid posterior/truth shapes in {samples_path}.")
    if simulation_id.shape != (samples.shape[0],):
        raise ValueError(f"Invalid simulation IDs in {samples_path}.")
    if samples.shape[2] != 2:
        raise ValueError(f"Expected two inferred parameters in {samples_path}.")
    if np.any(~np.isfinite(samples)) or np.any(~np.isfinite(truth)):
        raise ValueError(f"Non-finite posterior artifact in {samples_path}.")
    if len(np.unique(simulation_id)) != len(simulation_id):
        raise ValueError(f"Duplicate held-out simulation IDs in {samples_path}.")

    return RunArtifacts(
        directory=run_directory,
        seed=int(manifest["seeds"]["master"]),
        simulation_id=simulation_id,
        truth=truth,
        posterior_samples=samples,
        gate=dict(metrics["gate"]),
        dataset_sha256=dataset_digest,
        git_commit=str(metrics.get("git_commit", "unknown")),
    )


def select_truth_anchor_cases(
    truth: np.ndarray,
    simulation_id: np.ndarray,
    *,
    anchors: np.ndarray = DEFAULT_ANCHORS,
    bounds: np.ndarray = SUPPORT_BOUNDS,
) -> tuple[SelectedCase, ...]:
    """Select unique nearest cases using truth only, never posterior quality.

    Distances are measured after normalizing each target by its prior support
    width.  Ties are resolved by simulation ID, making the rule deterministic.
    """

    targets = np.asarray(truth, dtype=float)
    identifiers = np.asarray(simulation_id, dtype=np.int64)
    anchor_values = np.asarray(anchors, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError("truth must have shape [cases, 2].")
    if identifiers.shape != (targets.shape[0],):
        raise ValueError("simulation_id must have one value per truth row.")
    if anchor_values.ndim != 2 or anchor_values.shape[1] != 2:
        raise ValueError("anchors must have shape [anchors, 2].")
    if limits.shape != (2, 2) or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("bounds must contain two increasing [lower, upper] rows.")

    widths = limits[:, 1] - limits[:, 0]
    normalized_truth = (targets - limits[:, 0]) / widths
    normalized_anchors = (anchor_values - limits[:, 0]) / widths
    available = np.ones(targets.shape[0], dtype=bool)
    selected: list[SelectedCase] = []
    anchor_pairs = zip(anchor_values, normalized_anchors, strict=True)
    for anchor, normalized_anchor in anchor_pairs:
        distances = np.linalg.norm(normalized_truth - normalized_anchor, axis=1)
        candidates = np.flatnonzero(available)
        ordered = np.lexsort((identifiers[candidates], distances[candidates]))
        row = int(candidates[ordered[0]])
        available[row] = False
        selected.append(
            SelectedCase(
                row=row,
                simulation_id=int(identifiers[row]),
                anchor=(float(anchor[0]), float(anchor[1])),
                normalized_distance=float(distances[row]),
            )
        )
    return tuple(selected)


def pointwise_binomial_band(
    probabilities: np.ndarray,
    n_cases: int,
    *,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pointwise binomial interval for empirical coverage fractions."""

    values = np.asarray(probabilities, dtype=float)
    if n_cases <= 0:
        raise ValueError("n_cases must be positive.")
    if np.any((values <= 0.0) | (values >= 1.0)):
        raise ValueError("probabilities must lie strictly between zero and one.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one.")
    tail = (1.0 - confidence) / 2.0
    lower = stats.binom.ppf(tail, n_cases, values) / n_cases
    upper = stats.binom.ppf(1.0 - tail, n_cases, values) / n_cases
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def highest_density_thresholds(
    density: np.ndarray,
    probabilities: tuple[float, ...] = (0.95, 0.68),
) -> tuple[float, ...]:
    """Return density thresholds enclosing requested grid-mass fractions."""

    values = np.asarray(density, dtype=float)
    if values.ndim != 2 or np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("density must be a finite, non-negative 2D array.")
    if not np.any(values > 0.0):
        raise ValueError("density must contain positive mass.")
    requested = np.asarray(probabilities, dtype=float)
    if np.any((requested <= 0.0) | (requested >= 1.0)):
        raise ValueError("probabilities must lie strictly between zero and one.")

    ordered = np.sort(values.ravel())[::-1]
    cumulative = np.cumsum(ordered)
    cumulative /= cumulative[-1]
    thresholds = []
    for probability in requested:
        index = min(int(np.searchsorted(cumulative, probability)), len(ordered) - 1)
        thresholds.append(float(ordered[index]))
    return tuple(thresholds)


def _pooled_arrays(runs: list[RunArtifacts]) -> tuple[np.ndarray, np.ndarray]:
    samples = np.concatenate([run.posterior_samples for run in runs], axis=0)
    truth = np.concatenate([run.truth for run in runs], axis=0)
    return samples, truth


def _panel_label(axis: plt.Axes, label: str, *, y: float = 1.04) -> None:
    axis.text(
        -0.13,
        y,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )


def _save_figure(
    figure: plt.Figure,
    output_directory: Path,
    stem: str,
    *,
    title: str,
    description: str,
) -> dict[str, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for extension in ("pdf", "png"):
        destination = (output_directory / f"{stem}.{extension}").resolve()
        if extension == "pdf":
            metadata = {
                "Title": title,
                "Author": "coupled-retrieval",
                "Subject": description,
                "Keywords": "analytic proof of concept, simulation-based inference",
                "Creator": "coupled-retrieval publication preview",
            }
        else:
            metadata = {
                "Title": title,
                "Author": "coupled-retrieval",
                "Description": description,
                "Software": "Matplotlib / coupled-retrieval",
            }
        with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
            figure.savefig(
                destination,
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.06,
                facecolor="white",
                metadata=metadata,
            )
        paths[extension] = destination
    plt.close(figure)
    return paths


def _plot_calibration(
    runs: list[RunArtifacts], output_directory: Path
) -> tuple[dict[str, Path], dict[str, Any]]:
    pooled_samples, pooled_truth = _pooled_arrays(runs)
    levels = np.asarray((0.50, 0.68, 0.90, 0.95), dtype=float)
    pooled_coverage = expected_coverage_probability(
        pooled_samples, pooled_truth, levels.tolist()
    )
    pooled_values = np.stack([pooled_coverage[float(level)] for level in levels])
    coverage_lower, coverage_upper = pointwise_binomial_band(
        levels, pooled_truth.shape[0]
    )
    per_run_values = []
    for run in runs:
        coverage = expected_coverage_probability(
            run.posterior_samples, run.truth, levels.tolist()
        )
        per_run_values.append(np.stack([coverage[float(level)] for level in levels]))
    sbc = simulation_based_calibration(pooled_samples, pooled_truth, seed=420044)

    with plt.rc_context(PUBLICATION_STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.25))
        figure.suptitle("Marginal calibration diagnostics", y=0.995, fontsize=11)
        coverage_axis, pit_axis = axes

        band_x = np.linspace(0.47, 0.98, 300)
        band_lower, band_upper = pointwise_binomial_band(band_x, pooled_truth.shape[0])
        coverage_axis.fill_between(
            band_x,
            band_lower,
            band_upper,
            color="0.88",
            label="95% pointwise binomial band",
            zorder=0,
        )
        coverage_axis.plot(
            (0.47, 0.98),
            (0.47, 0.98),
            color="0.25",
            linestyle="--",
            linewidth=0.9,
            zorder=1,
        )
        seed_offsets = np.linspace(-0.004, 0.004, len(runs))
        for run_index, values in enumerate(per_run_values):
            for parameter in range(2):
                coverage_axis.scatter(
                    levels + seed_offsets[run_index],
                    values[:, parameter],
                    s=14,
                    facecolors="white",
                    edgecolors=TARGET_COLORS[parameter],
                    marker=TARGET_MARKERS[parameter],
                    linewidths=0.65,
                    alpha=0.55,
                    zorder=2,
                )
        for parameter in range(2):
            coverage_axis.plot(
                levels,
                pooled_values[:, parameter],
                color=TARGET_COLORS[parameter],
                marker=TARGET_MARKERS[parameter],
                markersize=5.0,
                label=TARGET_LABELS[parameter],
                zorder=3,
            )
        coverage_axis.set(
            xlim=(0.47, 0.98),
            ylim=(0.47, 0.98),
            xlabel="Nominal equal-tail probability",
            ylabel="Empirical coverage",
            title=f"Coverage across {pooled_truth.shape[0]:,} held-out cases",
        )
        coverage_axis.set_aspect("equal", adjustable="box")
        coverage_axis.legend(loc="upper left", handlelength=1.6)
        coverage_axis.text(
            0.03,
            0.04,
            "large: pooled  |  small open: individual seeds",
            transform=coverage_axis.transAxes,
            fontsize=6.8,
            color="0.35",
        )

        pit_axis.axhspan(
            -sbc.dkw_95_bound,
            sbc.dkw_95_bound,
            color="0.88",
            label=rf"95% DKW band ($\epsilon$={sbc.dkw_95_bound:.3f})",
            zorder=0,
        )
        pit_axis.axhline(0.0, color="0.25", linestyle="--", linewidth=0.9)
        expected = np.arange(1, pooled_truth.shape[0] + 1) / pooled_truth.shape[0]
        for parameter in range(2):
            ordered = np.sort(sbc.randomized_quantiles[:, parameter])
            residual = expected - ordered
            pit_axis.plot(
                ordered,
                residual,
                color=TARGET_COLORS[parameter],
                label=(
                    f"{TARGET_LABELS[parameter]}  "
                    f"$D$={sbc.ecdf_maximum_deviation[parameter]:.3f}"
                ),
            )
        maximum = max(
            0.035,
            float(np.max(np.abs(sbc.ecdf_maximum_deviation))) + 0.007,
        )
        pit_axis.set(
            xlim=(0.0, 1.0),
            ylim=(-maximum, maximum),
            xlabel="Randomized posterior rank quantile, $u$",
            ylabel=r"ECDF residual, $F_n(u)-u$",
            title="Pooled marginal rank diagnostic",
        )
        pit_axis.legend(loc="lower left", handlelength=1.6)
        _panel_label(coverage_axis, "a", y=1.10)
        _panel_label(pit_axis, "b", y=1.10)
        figure.text(
            0.01,
            0.008,
            "ANALYTIC PoC  •  synthetic held-out data  •  pooled separate fits "
            "are a robustness view, not one SBC experiment",
            fontsize=6.7,
            color="0.32",
        )
        figure.tight_layout(rect=(0.0, 0.045, 1.0, 0.96), w_pad=2.0)

    paths = _save_figure(
        figure,
        output_directory,
        "figure_01_marginal_calibration",
        title="Marginal calibration diagnostics",
        description="Analytic PoC coverage and pooled randomized-rank ECDF residuals.",
    )
    statistics = {
        "coverage": {
            f"{level:.2f}": [float(value) for value in actual]
            for level, actual in pooled_coverage.items()
        },
        "sbc_ecdf_maximum_deviation": [
            float(value) for value in sbc.ecdf_maximum_deviation
        ],
        "sbc_dkw_95_bound": float(sbc.dkw_95_bound),
        "sbc_within_dkw_95": [
            bool(value <= sbc.dkw_95_bound) for value in sbc.ecdf_maximum_deviation
        ],
        "pointwise_binomial_95_bounds": {
            f"{level:.2f}": [float(lower), float(upper)]
            for level, lower, upper in zip(
                levels, coverage_lower, coverage_upper, strict=True
            )
        },
        "coverage_within_pointwise_binomial_95": (
            (pooled_values >= coverage_lower[:, None])
            & (pooled_values <= coverage_upper[:, None])
        ).tolist(),
    }
    return paths, statistics


def _binned_case_medians(
    truth: np.ndarray,
    medians: np.ndarray,
    lower: float,
    upper: float,
    *,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(lower, upper, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    median_values = np.full(n_bins, np.nan)
    quantile_low = np.full(n_bins, np.nan)
    quantile_high = np.full(n_bins, np.nan)
    for index in range(n_bins):
        inclusive = index == n_bins - 1
        mask = (truth >= edges[index]) & (
            (truth <= edges[index + 1]) if inclusive else (truth < edges[index + 1])
        )
        if np.any(mask):
            median_values[index] = np.median(medians[mask])
            quantile_low[index], quantile_high[index] = np.quantile(
                medians[mask], (0.16, 0.84)
            )
    return centers, median_values, quantile_low, quantile_high


def _plot_recovery(
    runs: list[RunArtifacts], output_directory: Path
) -> tuple[dict[str, Path], dict[str, Any]]:
    samples, truth = _pooled_arrays(runs)
    medians = np.median(samples, axis=1)
    posterior_mae = np.mean(np.abs(medians - truth), axis=0)
    weights = np.asarray([run.n_test_cases for run in runs], dtype=float)
    prior_mae = np.average(
        np.asarray([run.gate["prior_mae"] for run in runs], dtype=float),
        axis=0,
        weights=weights,
    )
    improvement = 1.0 - posterior_mae / prior_mae

    with plt.rc_context(PUBLICATION_STYLE):
        figure = plt.figure(figsize=(7.2, 3.45))
        grid = figure.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.045), wspace=0.28)
        axes = np.asarray(
            (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]))
        )
        colorbar_axis = figure.add_subplot(grid[0, 2])
        figure.suptitle("Held-out posterior-median recovery", y=0.995, fontsize=11)
        hexagons = []
        for parameter, axis in enumerate(axes):
            lower, upper = SUPPORT_BOUNDS[parameter]
            hexagon = axis.hexbin(
                truth[:, parameter],
                medians[:, parameter],
                gridsize=38,
                extent=(lower, upper, lower, upper),
                mincnt=1,
                cmap="Blues",
                norm=LogNorm(vmin=1),
                linewidths=0.0,
                rasterized=True,
            )
            hexagons.append(hexagon)
            axis.plot(
                (lower, upper),
                (lower, upper),
                color="0.22",
                linestyle="--",
                linewidth=0.9,
                label="identity",
            )
            centers, central, quantile_low, quantile_high = _binned_case_medians(
                truth[:, parameter], medians[:, parameter], lower, upper
            )
            axis.fill_between(
                centers,
                quantile_low,
                quantile_high,
                color=TARGET_COLORS[parameter],
                alpha=0.13,
                linewidth=0.0,
            )
            axis.plot(
                centers,
                central,
                color=TARGET_COLORS[parameter],
                marker=TARGET_MARKERS[parameter],
                markersize=3.2,
                label="binned median",
            )
            axis.set(
                xlim=(lower, upper),
                ylim=(lower, upper),
                xlabel=f"True {TARGET_LABELS[parameter]}",
                ylabel=f"Posterior median {TARGET_LABELS[parameter]}",
                title=TARGET_LABELS[parameter],
            )
            axis.set_aspect("equal", adjustable="box")
            axis.text(
                0.04,
                0.94,
                f"MAE = {posterior_mae[parameter]:.3g}\n"
                f"gain vs prior median = {improvement[parameter]:.1%}",
                transform=axis.transAxes,
                va="top",
                fontsize=7.4,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "0.80",
                    "alpha": 0.90,
                },
            )
            _panel_label(axis, chr(ord("a") + parameter))

        maximum_count = max(float(np.max(item.get_array())) for item in hexagons)
        common_norm = LogNorm(vmin=1, vmax=maximum_count)
        for hexagon in hexagons:
            hexagon.set_norm(common_norm)
        colorbar = figure.colorbar(hexagons[0], cax=colorbar_axis)
        colorbar.set_label("Held-out cases per hexagon")
        axes[0].legend(loc="lower right")
        figure.text(
            0.01,
            0.008,
            "ANALYTIC PoC  •  synthetic held-out data  •  all 4,500 cases shown  "
            "•  shaded curve spans 16–84% of case medians per truth bin",
            fontsize=6.7,
            color="0.32",
        )
        figure.subplots_adjust(left=0.075, right=0.965, bottom=0.15, top=0.87)

    paths = _save_figure(
        figure,
        output_directory,
        "figure_02_heldout_recovery",
        title="Held-out posterior-median recovery",
        description="Recovery over all held-out cases from three analytic PoC fits.",
    )
    return paths, {
        "posterior_mae": [float(value) for value in posterior_mae],
        "prior_median_mae": [float(value) for value in prior_mae],
        "mae_improvement_fraction": [float(value) for value in improvement],
    }


def _posterior_density_grid(
    samples: np.ndarray, *, grid_size: int = 150
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = np.linspace(*SUPPORT_BOUNDS[0], grid_size)
    y_values = np.linspace(*SUPPORT_BOUNDS[1], grid_size)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    kernel = stats.gaussian_kde(np.asarray(samples, dtype=float).T)
    positions = np.vstack((x_grid.ravel(), y_grid.ravel()))
    density = kernel(positions).reshape(x_grid.shape)
    return x_grid, y_grid, density


def _plot_joint_examples(
    reference_run: RunArtifacts,
    output_directory: Path,
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    selected = select_truth_anchor_cases(
        reference_run.truth, reference_run.simulation_id
    )
    with plt.rc_context(PUBLICATION_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.65), sharex=True, sharey=True)
        figure.suptitle(
            "Illustrative joint posteriors at predeclared truth-space anchors",
            y=0.995,
            fontsize=11,
        )
        for panel, (axis, case) in enumerate(zip(axes.flat, selected, strict=True)):
            draws = reference_run.posterior_samples[case.row]
            truth = reference_run.truth[case.row]
            median = np.median(draws, axis=0)
            x_grid, y_grid, density = _posterior_density_grid(draws)
            threshold_95, threshold_68 = highest_density_thresholds(density)
            top = float(np.max(density)) * (1.0 + 1e-9)
            axis.scatter(
                draws[:, 0],
                draws[:, 1],
                s=4,
                color="#0072B2",
                alpha=0.10,
                linewidths=0.0,
                rasterized=True,
            )
            axis.contourf(
                x_grid,
                y_grid,
                density,
                levels=(threshold_95, threshold_68, top),
                colors=("#BBD7EA", "#4C9FD1"),
                alpha=0.72,
            )
            axis.contour(
                x_grid,
                y_grid,
                density,
                levels=(threshold_95, threshold_68),
                colors=("#4A7FA3", "#005A8D"),
                linewidths=(0.8, 1.0),
            )
            axis.scatter(
                truth[0],
                truth[1],
                s=76,
                marker="*",
                color="#D55E00",
                edgecolor="white",
                linewidth=0.7,
                zorder=5,
            )
            axis.scatter(
                median[0],
                median[1],
                s=32,
                marker="x",
                color="black",
                linewidth=1.2,
                zorder=5,
            )
            axis.set(
                xlim=tuple(SUPPORT_BOUNDS[0]),
                ylim=tuple(SUPPORT_BOUNDS[1]),
                title=(
                    f"ID {case.simulation_id}  |  truth "
                    f"({truth[0]:.2f}, {truth[1]:.2f})"
                ),
            )
            _panel_label(axis, chr(ord("a") + panel))
        for axis in axes[:, 0]:
            axis.set_ylabel(TARGET_LABELS[1])
        for axis in axes[1, :]:
            axis.set_xlabel(TARGET_LABELS[0])
        handles = (
            Patch(facecolor="#4C9FD1", alpha=0.72, label="68% KDE region"),
            Patch(facecolor="#BBD7EA", alpha=0.72, label="95% KDE region"),
            Line2D(
                (),
                (),
                marker="*",
                linestyle="none",
                color="#D55E00",
                markersize=9,
                label="truth",
            ),
            Line2D(
                (),
                (),
                marker="x",
                linestyle="none",
                color="black",
                markersize=6,
                label="posterior median",
            ),
        )
        figure.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.944),
            ncol=4,
            handlelength=1.4,
            columnspacing=1.4,
        )
        figure.text(
            0.01,
            0.008,
            f"ANALYTIC PoC  •  synthetic held-out data  •  reference seed "
            f"{reference_run.seed}  •  selection uses truth only, never recovery "
            "error or posterior width",
            fontsize=6.7,
            color="0.32",
        )
        figure.subplots_adjust(
            left=0.085, right=0.985, bottom=0.09, top=0.87, hspace=0.28, wspace=0.16
        )

    paths = _save_figure(
        figure,
        output_directory,
        "figure_03_joint_examples",
        title="Illustrative joint posterior examples",
        description=(
            "Truth-only selected joint posterior examples from the analytic PoC."
        ),
    )
    selection_manifest = [
        {
            "anchor": list(case.anchor),
            "simulation_id": case.simulation_id,
            "row": case.row,
            "normalized_distance": case.normalized_distance,
            "truth": [float(value) for value in reference_run.truth[case.row]],
        }
        for case in selected
    ]
    return paths, selection_manifest


def _plot_seed_stability(
    runs: list[RunArtifacts], output_directory: Path
) -> tuple[dict[str, Path], dict[str, Any]]:
    ordered_runs = sorted(runs, key=lambda run: run.seed)
    seeds = np.asarray([run.seed for run in ordered_runs])
    coverage_error = np.asarray(
        [run.gate["maximum_coverage_error"] for run in ordered_runs], dtype=float
    )
    improvement = np.asarray(
        [run.gate["mae_improvement_fraction"] for run in ordered_runs], dtype=float
    )
    contraction = np.asarray(
        [run.gate["contraction"] for run in ordered_runs], dtype=float
    )

    with plt.rc_context(PUBLICATION_STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
        figure.suptitle("Independent-seed stability", y=0.995, fontsize=11)
        metric_sets = (
            (coverage_error, "Maximum coverage miss", 0.10),
            (improvement, "MAE gain vs prior median", 0.05),
            (contraction, "Posterior-std contraction", 0.0),
        )
        for panel, (axis, (values, title, threshold)) in enumerate(
            zip(axes, metric_sets, strict=True)
        ):
            if values.ndim == 1:
                axis.plot(seeds, values, color="0.55", linewidth=0.8)
                axis.scatter(seeds, values, color="0.15", s=27, zorder=3)
            else:
                for parameter in range(2):
                    axis.plot(
                        seeds,
                        values[:, parameter],
                        color=TARGET_COLORS[parameter],
                        marker=TARGET_MARKERS[parameter],
                        markersize=4.5,
                        label=TARGET_LABELS[parameter],
                    )
            axis.axhline(
                threshold,
                color="0.35",
                linestyle="--",
                linewidth=0.8,
                label="declared gate" if panel < 2 else None,
            )
            axis.set(title=title, xlabel="Training/simulation seed", xticks=seeds)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            axis.grid(axis="y", color="0.90", linewidth=0.55)
            _panel_label(axis, chr(ord("a") + panel))

        axes[0].set_ylim(0.0, 0.11)
        axes[1].set_ylim(0.0, max(0.33, float(np.max(improvement)) + 0.03))
        axes[2].set_ylim(0.0, max(0.23, float(np.max(contraction)) + 0.03))
        axes[0].set_ylabel("Absolute fraction")
        axes[0].legend(loc="upper left")
        axes[1].legend(loc="lower left")
        axes[2].legend(loc="lower left")
        figure.text(
            0.01,
            0.008,
            "ANALYTIC PoC  •  synthetic held-out data  •  every seed-level result "
            "shown; no mean±SD summary for n=3",
            fontsize=6.7,
            color="0.32",
        )
        figure.tight_layout(rect=(0.0, 0.07, 1.0, 0.94), w_pad=1.45)

    paths = _save_figure(
        figure,
        output_directory,
        "figure_04_seed_stability",
        title="Independent-seed stability",
        description="All seed-level analytic PoC gate metrics without aggregation.",
    )
    return paths, {
        "seeds": [int(value) for value in seeds],
        "maximum_coverage_error": [float(value) for value in coverage_error],
        "mae_improvement_fraction": improvement.tolist(),
        "posterior_std_contraction": contraction.tolist(),
    }


def _plot_public_spectrum(
    spectrum_path: Path, output_directory: Path
) -> tuple[dict[str, Path], dict[str, Any]]:
    frame = load_cds_fig4(spectrum_path)
    order = (
        frame.groupby("instrument", observed=True)["wavelength_um"]
        .min()
        .sort_values()
        .index.tolist()
    )
    colors = ("#CC79A7", "#0072B2", "#009E73", "#E69F00")
    labels = {
        "O2": "NIRISS O2",
        "O1": "NIRISS O1",
        "NRS1": "NIRSpec NRS1",
        "NRS2": "NIRSpec NRS2",
    }
    with plt.rc_context(PUBLICATION_STYLE):
        figure, axis = plt.subplots(figsize=(7.2, 3.15))
        figure.suptitle("Public K2-18 b transmission spectrum", y=0.995, fontsize=11)
        for instrument, color in zip(order, colors, strict=False):
            subset = frame.loc[frame["instrument"] == instrument]
            axis.errorbar(
                subset["wavelength_um"],
                subset["depth_ppm"],
                xerr=subset["wavelength_half_width_um"],
                yerr=np.vstack(
                    (
                        subset["uncertainty_minus_ppm"],
                        subset["uncertainty_plus_ppm"],
                    )
                ),
                fmt="o",
                markersize=3.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.35,
                color=color,
                ecolor=color,
                elinewidth=0.65,
                alpha=0.86,
                capsize=0,
                label=labels.get(str(instrument), str(instrument)),
                rasterized=False,
            )
        axis.set(
            xlabel=r"Wavelength [$\mu$m]",
            ylabel="Transit depth [ppm]",
            xlim=(0.67, 5.22),
        )
        axis.grid(axis="y", color="0.91", linewidth=0.55)
        axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))
        axis.text(
            0.985,
            0.055,
            "PUBLIC DATA ONLY\nno retrieval or model fit",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#9C3B24",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#FFF7F2",
                "edgecolor": "#D8A38F",
            },
        )
        figure.text(
            0.01,
            0.008,
            "Stevenson et al. (2025), AJ 170, 257  •  CDS J/AJ/170/257 "
            "fig4.dat  •  asymmetric reported uncertainties",
            fontsize=6.7,
            color="0.32",
        )
        figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))

    paths = _save_figure(
        figure,
        output_directory,
        "figure_05_public_k218b_spectrum",
        title="Public K2-18 b transmission spectrum",
        description="Data-only view of Stevenson et al. (2025) CDS Figure 4 table.",
    )
    return paths, {
        "path": str(spectrum_path.resolve()),
        "sha256": sha256_file(spectrum_path),
        "n_rows": int(len(frame)),
        "instrument_counts": {
            str(key): int(value)
            for key, value in frame["instrument"].value_counts().sort_index().items()
        },
    }


def generate_publication_preview(
    run_directories: list[str | Path],
    output_directory: str | Path,
    *,
    public_spectrum_path: str | Path | None = None,
) -> Path:
    """Generate the complete PDF/PNG figure preview and provenance manifest."""

    if not run_directories:
        raise ValueError("At least one PoC run directory is required.")
    runs = sorted(
        [load_run_artifacts(directory) for directory in run_directories],
        key=lambda run: run.seed,
    )
    seeds = [run.seed for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Run seeds must be unique, got {seeds}.")
    draw_counts = {run.posterior_samples.shape[1] for run in runs}
    if len(draw_counts) != 1:
        raise ValueError("All runs must have the same posterior draw count.")
    commits = {run.git_commit for run in runs}
    if len(commits) != 1:
        raise ValueError(f"Runs were produced from different commits: {commits}.")

    output = Path(output_directory).resolve()
    figure_entries: dict[str, dict[str, Any]] = {}
    calibration_paths, calibration_statistics = _plot_calibration(runs, output)
    figure_entries["figure_01_marginal_calibration"] = {
        "files": calibration_paths,
        "caption": (
            "Pooled and seed-level marginal coverage with exact pointwise "
            "binomial bands, and pooled randomized-rank ECDF residuals. The "
            "H2O marginal exceeds the 95% DKW band, and its 90% and 95% "
            "coverage points lie just below their pointwise bands. The pooled "
            "view combines separate model fits and is not a single SBC experiment."
        ),
        "statistics": calibration_statistics,
    }
    recovery_paths, recovery_statistics = _plot_recovery(runs, output)
    figure_entries["figure_02_heldout_recovery"] = {
        "files": recovery_paths,
        "caption": (
            "Posterior-median recovery across every held-out case. Reported "
            "gain is relative to each run's training-prior median baseline."
        ),
        "statistics": recovery_statistics,
    }
    reference_run = runs[0]
    joint_paths, selection = _plot_joint_examples(reference_run, output)
    figure_entries["figure_03_joint_examples"] = {
        "files": joint_paths,
        "caption": (
            "Illustrative joint posterior densities selected only by proximity "
            "to four fixed truth-space anchors; these panels are not a joint "
            "calibration test."
        ),
        "selection": {
            "reference_seed": reference_run.seed,
            "rule": (
                "nearest unique held-out truth to each fixed anchor after "
                "normalizing by target support width; simulation ID breaks ties"
            ),
            "cases": selection,
        },
    }
    stability_paths, stability_statistics = _plot_seed_stability(runs, output)
    figure_entries["figure_04_seed_stability"] = {
        "files": stability_paths,
        "caption": (
            "All independent-seed gate metrics. No mean or standard-deviation "
            "summary is shown because only three runs are available."
        ),
        "statistics": stability_statistics,
    }
    public_input: dict[str, Any] | None = None
    if public_spectrum_path is not None:
        spectrum_path = Path(public_spectrum_path).resolve()
        spectrum_paths, public_input = _plot_public_spectrum(spectrum_path, output)
        figure_entries["figure_05_public_k218b_spectrum"] = {
            "files": spectrum_paths,
            "caption": (
                "Data-only visualization of the public K2-18 b spectrum. The "
                "analytic PoC was not fit to these observations."
            ),
        }

    serializable_figures: dict[str, dict[str, Any]] = {}
    for key, entry in figure_entries.items():
        converted = dict(entry)
        converted["files"] = {
            extension: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for extension, path in entry["files"].items()
        }
        serializable_figures[key] = converted

    repository = Path(__file__).resolve().parents[2]
    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "generator_git_commit": git_hash(repository),
        "generator_source_sha256": sha256_file(Path(__file__)),
        "artifact_git_commit": next(iter(commits)),
        "warning": (
            "Publication-style preview of an analytic statistical proof of "
            "concept. These figures do not establish astrophysical validity, "
            "joint calibration, or readiness for scientific claims."
        ),
        "runs": [
            {
                "directory": str(run.directory),
                "seed": run.seed,
                "dataset_sha256": run.dataset_sha256,
                "posterior_archive_sha256": sha256_file(
                    run.directory / "test_posterior_samples.npz"
                ),
                "n_test_cases": run.n_test_cases,
                "n_posterior_draws": int(run.posterior_samples.shape[1]),
            }
            for run in runs
        ],
        "public_spectrum": public_input,
        "figures": serializable_figures,
    }
    manifest_path = output / "figure_manifest.json"
    write_json_atomic(manifest, manifest_path)
    return manifest_path.resolve()
