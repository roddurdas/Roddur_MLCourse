"""Compact, publication-legible diagnostics for the analytic PoC."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coupled_retrieval.training.trainer import TrainingResult
from coupled_retrieval.validation.evaluate_poc import GateDecision

TARGET_LABELS = (r"$f_{\rm water}$", r"$\log_{10} X_{\rm H_2O}$")


def plot_poc_diagnostics(
    *,
    result: TrainingResult,
    posterior_samples: np.ndarray,
    truth: np.ndarray,
    gate: GateDecision,
    output_path: str | Path,
) -> Path:
    """Plot learning curves, recovery, and marginal expected coverage.

    Args:
        result: Trainer history.
        posterior_samples: Physical posterior draws ``[N,S,2]``.
        truth: Physical test truth ``[N,2]``.
        gate: Computed gate metrics.
        output_path: PNG/PDF destination.

    Returns:
        Resolved figure path.
    """

    samples = np.asarray(posterior_samples, dtype=float)
    targets = np.asarray(truth, dtype=float)
    if samples.ndim != 3 or targets.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError("Posterior/truth shapes violate [N,S,P]/[N,P].")

    blue = "#0072B2"
    orange = "#D55E00"
    green = "#009E73"
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.dpi": 300,
        }
    ):
        figure, axes = plt.subplots(2, 2, figsize=(8.0, 6.4), constrained_layout=True)
        epochs = [item.epoch for item in result.history]
        axes[0, 0].plot(
            epochs,
            [item.train_nll for item in result.history],
            color=blue,
            label="train",
        )
        axes[0, 0].plot(
            epochs,
            [item.validation_nll for item in result.history],
            color=orange,
            label="validation",
        )
        axes[0, 0].axvline(
            result.best_epoch, color="0.4", linestyle="--", linewidth=0.9
        )
        axes[0, 0].set(
            xlabel="Epoch", ylabel="Negative log likelihood", title="Learning curve"
        )
        axes[0, 0].legend(frameon=False)

        medians = np.median(samples, axis=1)
        limits = ((0.0, 1.0), (-6.0, -1.0))
        for parameter, axis in enumerate((axes[0, 1], axes[1, 0])):
            axis.scatter(
                targets[:, parameter],
                medians[:, parameter],
                s=7,
                alpha=0.28,
                color=blue if parameter == 0 else green,
                rasterized=True,
            )
            axis.plot(limits[parameter], limits[parameter], color="0.25", linewidth=1)
            axis.set(
                xlim=limits[parameter],
                ylim=limits[parameter],
                xlabel=f"True {TARGET_LABELS[parameter]}",
                ylabel=f"Posterior median {TARGET_LABELS[parameter]}",
                title=f"Recovery (MAE={gate.posterior_mae[parameter]:.3g})",
            )

        coverage_items = sorted(
            (float(key), value) for key, value in gate.coverage.items()
        )
        nominal = np.asarray([item[0] for item in coverage_items])
        actual = np.asarray([item[1] for item in coverage_items])
        axes[1, 1].plot([0, 1], [0, 1], color="0.3", linestyle="--", label="ideal")
        axes[1, 1].plot(
            nominal, actual[:, 0], marker="o", color=blue, label=TARGET_LABELS[0]
        )
        axes[1, 1].plot(
            nominal, actual[:, 1], marker="s", color=green, label=TARGET_LABELS[1]
        )
        axes[1, 1].fill_between(
            nominal,
            np.maximum(0.0, nominal - 0.10),
            np.minimum(1.0, nominal + 0.10),
            color="0.8",
            alpha=0.35,
            label="PoC tolerance",
        )
        axes[1, 1].set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Nominal coverage",
            ylabel="Empirical coverage",
            title=f"Calibration gate: {'PASS' if gate.passed else 'NO-GO'}",
        )
        axes[1, 1].legend(frameon=False)
        for axis in axes.flat:
            axis.grid(alpha=0.18, linewidth=0.6)

        destination = Path(output_path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, bbox_inches="tight")
        plt.close(figure)
    return destination
