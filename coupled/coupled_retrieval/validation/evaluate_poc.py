"""Held-out MDN sampling, recovery metrics, and predeclared PoC gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from coupled_retrieval.data.preprocessing import (
    BoundedLogitTransform,
    PreprocessedBatch,
)
from coupled_retrieval.models.mdn import MixtureDensityNetwork
from coupled_retrieval.validation.coverage_tests import (
    expected_coverage_probability,
    simulation_based_calibration,
)


@dataclass(frozen=True)
class GateDecision:
    """Machine-readable go/no-go result for the analytic MDN milestone."""

    passed: bool
    finite: bool
    support_valid: bool
    coverage_within_tolerance: bool
    beats_prior_mae: bool
    has_positive_contraction: bool
    posterior_mae: tuple[float, float]
    prior_mae: tuple[float, float]
    mae_improvement_fraction: tuple[float, float]
    posterior_std_median: tuple[float, float]
    prior_std: tuple[float, float]
    contraction: tuple[float, float]
    coverage: dict[str, tuple[float, float]]
    maximum_coverage_error: float
    sbc_ecdf_deviation: tuple[float, float]
    sbc_dkw_95_bound: float
    sbc_ks_pvalues_diagnostic_only: tuple[float, float]
    test_nll_transformed: float

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe evaluation output."""

        return asdict(self)


@torch.no_grad()
def sample_mdn_posterior(
    model: MixtureDensityNetwork,
    batch: PreprocessedBatch,
    transform: BoundedLogitTransform,
    *,
    n_samples: int,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    """Draw physical posterior samples and evaluate transformed-space test NLL."""

    if n_samples <= 0 or batch_size <= 0:
        raise ValueError("n_samples and batch_size must be positive.")
    selected = torch.device(device)
    model.to(selected)
    model.eval()
    chunks: list[np.ndarray] = []
    nll_total = 0.0
    count = len(batch.simulation_id)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        scalars = torch.as_tensor(
            batch.scalar_features[start:stop], dtype=torch.float32, device=selected
        )
        spectra = torch.as_tensor(
            batch.spectrum_channels[start:stop], dtype=torch.float32, device=selected
        )
        targets = torch.as_tensor(
            batch.targets[start:stop], dtype=torch.float32, device=selected
        )
        draws = model.sample(scalars, spectra, n_samples=n_samples)
        log_probability = model.log_prob(targets, scalars, spectra)
        if not torch.isfinite(draws).all() or not torch.isfinite(log_probability).all():
            raise FloatingPointError("MDN produced non-finite held-out output.")
        chunks.append(draws.cpu().numpy().astype(np.float64, copy=False))
        nll_total += float((-log_probability).sum().cpu())
    transformed_samples = np.concatenate(chunks, axis=0)
    physical_samples = transform.inverse(transformed_samples)
    return physical_samples, nll_total / count


def evaluate_gate(
    posterior_samples: np.ndarray,
    physical_truth: np.ndarray,
    training_physical_targets: np.ndarray,
    *,
    test_nll_transformed: float,
    coverage_levels: tuple[float, ...] | list[float],
    coverage_tolerance: float = 0.10,
    minimum_mae_improvement_fraction: float = 0.05,
    seed: int = 42,
) -> GateDecision:
    """Evaluate a conservative, explicitly limited proof-of-concept gate.

    Passing means the MDN is finite, calibrated to the configured loose PoC
    tolerance, and more informative than a prior-median point summary. It is not
    evidence that the analytic simulator is astrophysically valid.
    """

    samples = np.asarray(posterior_samples, dtype=float)
    truth = np.asarray(physical_truth, dtype=float)
    training_targets = np.asarray(training_physical_targets, dtype=float)
    if samples.ndim != 3 or truth.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError("Posterior/truth shapes violate the [N,S,P]/[N,P] contract.")
    if training_targets.ndim != 2 or training_targets.shape[1] != samples.shape[2]:
        raise ValueError("training_physical_targets must have shape [N_train,P].")
    finite = bool(
        np.all(np.isfinite(samples))
        and np.all(np.isfinite(truth))
        and np.isfinite(test_nll_transformed)
    )
    support_valid = bool(
        np.all((samples[..., 0] >= 0.0) & (samples[..., 0] <= 1.0))
        and np.all((samples[..., 1] >= -6.0) & (samples[..., 1] <= -1.0))
    )
    posterior_median = np.median(samples, axis=1)
    posterior_mae = np.mean(np.abs(posterior_median - truth), axis=0)
    prior_median = np.median(training_targets, axis=0)
    prior_mae = np.mean(np.abs(prior_median - truth), axis=0)
    improvement = 1.0 - posterior_mae / prior_mae
    beats_prior = bool(np.all(improvement >= minimum_mae_improvement_fraction))

    posterior_std = np.std(samples, axis=1, ddof=0)
    posterior_std_median = np.median(posterior_std, axis=0)
    prior_std = np.std(training_targets, axis=0, ddof=0)
    contraction = 1.0 - posterior_std_median / prior_std
    # A joint-retrieval gate must not hide a diffuse target behind contraction
    # in the other marginal.
    has_contraction = bool(np.all(contraction > 0.0))

    coverage = expected_coverage_probability(samples, truth, coverage_levels)
    coverage_errors = [np.abs(actual - level) for level, actual in coverage.items()]
    maximum_coverage_error = float(np.max(np.stack(coverage_errors)))
    coverage_ok = maximum_coverage_error <= coverage_tolerance
    sbc = simulation_based_calibration(samples, truth, seed=seed)
    passed = bool(
        finite and support_valid and coverage_ok and beats_prior and has_contraction
    )
    return GateDecision(
        passed=passed,
        finite=finite,
        support_valid=support_valid,
        coverage_within_tolerance=coverage_ok,
        beats_prior_mae=beats_prior,
        has_positive_contraction=has_contraction,
        posterior_mae=tuple(float(value) for value in posterior_mae),
        prior_mae=tuple(float(value) for value in prior_mae),
        mae_improvement_fraction=tuple(float(value) for value in improvement),
        posterior_std_median=tuple(float(value) for value in posterior_std_median),
        prior_std=tuple(float(value) for value in prior_std),
        contraction=tuple(float(value) for value in contraction),
        coverage={
            f"{level:.2f}": tuple(float(value) for value in actual)
            for level, actual in coverage.items()
        },
        maximum_coverage_error=maximum_coverage_error,
        sbc_ecdf_deviation=tuple(float(value) for value in sbc.ecdf_maximum_deviation),
        sbc_dkw_95_bound=sbc.dkw_95_bound,
        sbc_ks_pvalues_diagnostic_only=tuple(float(value) for value in sbc.ks_pvalues),
        test_nll_transformed=float(test_nll_transformed),
    )
