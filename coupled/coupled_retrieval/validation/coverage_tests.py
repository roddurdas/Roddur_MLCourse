"""Simulation-based calibration and expected-coverage computations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SBCResult:
    """Marginal rank statistics for posterior samples from IID test pairs."""

    ranks: np.ndarray
    randomized_quantiles: np.ndarray
    ks_statistics: np.ndarray
    ks_pvalues: np.ndarray
    ecdf_maximum_deviation: np.ndarray
    dkw_95_bound: float


def posterior_ranks(
    posterior_samples: np.ndarray,
    truth: np.ndarray,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate randomized ranks, handling any numerical ties fairly.

    Args:
        posterior_samples: Array ``[cases, draws, parameters]``.
        truth: True parameters ``[cases, parameters]``.
        seed: Tie-randomization seed.

    Returns:
        Integer ranks and randomized unit-interval rank quantiles.
    """

    samples = np.asarray(posterior_samples, dtype=float)
    targets = np.asarray(truth, dtype=float)
    if samples.ndim != 3 or targets.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError(
            "Expected posterior_samples [N,S,P] and truth [N,P], got "
            f"{samples.shape} and {targets.shape}."
        )
    if np.any(~np.isfinite(samples)) or np.any(~np.isfinite(targets)):
        raise ValueError("Posterior samples and truth must be finite.")
    lower = np.sum(samples < targets[:, None, :], axis=1)
    ties = np.sum(samples == targets[:, None, :], axis=1)
    generator = np.random.default_rng(seed)
    offsets = np.floor(generator.random(ties.shape) * (ties + 1)).astype(int)
    ranks = lower + offsets
    # Randomization within the discrete rank cell makes a continuous PIT under
    # exact calibration, while retaining integer ranks for histograms.
    quantiles = (ranks + generator.random(ranks.shape)) / (samples.shape[1] + 1)
    return ranks, quantiles


def simulation_based_calibration(
    posterior_samples: np.ndarray,
    truth: np.ndarray,
    *,
    seed: int = 0,
) -> SBCResult:
    """Summarize marginal SBC ranks with ECDF deviations and KS diagnostics.

    A non-rejection KS p-value is not treated as proof of calibration. The DKW
    bound and raw rank/PIT values are returned for predeclared graphical and
    simultaneous diagnostics.
    """

    ranks, quantiles = posterior_ranks(posterior_samples, truth, seed=seed)
    n_cases, n_parameters = quantiles.shape
    ks_statistics = np.empty(n_parameters)
    ks_pvalues = np.empty(n_parameters)
    deviations = np.empty(n_parameters)
    expected = np.arange(1, n_cases + 1) / n_cases
    for parameter in range(n_parameters):
        test = stats.kstest(quantiles[:, parameter], "uniform")
        ks_statistics[parameter] = test.statistic
        ks_pvalues[parameter] = test.pvalue
        ordered = np.sort(quantiles[:, parameter])
        deviations[parameter] = np.max(
            np.maximum(
                np.abs(expected - ordered), np.abs((expected - 1 / n_cases) - ordered)
            )
        )
    dkw_bound = float(np.sqrt(np.log(2.0 / 0.05) / (2.0 * n_cases)))
    return SBCResult(
        ranks=ranks,
        randomized_quantiles=quantiles,
        ks_statistics=ks_statistics,
        ks_pvalues=ks_pvalues,
        ecdf_maximum_deviation=deviations,
        dkw_95_bound=dkw_bound,
    )


def expected_coverage_probability(
    posterior_samples: np.ndarray,
    truth: np.ndarray,
    confidence_levels: tuple[float, ...] | list[float] = (0.50, 0.68, 0.90, 0.95),
) -> dict[float, np.ndarray]:
    """Compute marginal equal-tail coverage for each requested level."""

    samples = np.asarray(posterior_samples, dtype=float)
    targets = np.asarray(truth, dtype=float)
    if samples.ndim != 3 or targets.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError("posterior_samples/truth shapes violate [N,S,P]/[N,P].")
    output: dict[float, np.ndarray] = {}
    for level in confidence_levels:
        numeric_level = float(level)
        if not 0.0 < numeric_level < 1.0:
            raise ValueError(f"Coverage level must be in (0,1), got {level}.")
        tail = (1.0 - numeric_level) / 2.0
        lower = np.quantile(samples, tail, axis=1)
        upper = np.quantile(samples, 1.0 - tail, axis=1)
        output[numeric_level] = np.mean((targets >= lower) & (targets <= upper), axis=0)
    return output
