"""Objectives and posterior-contraction diagnostics."""

from __future__ import annotations

import torch


def npe_loss(log_prob: torch.Tensor) -> torch.Tensor:
    """Return mean negative conditional log likelihood.

    Args:
        log_prob: One finite log-density value per simulation.

    Returns:
        Scalar negative log likelihood.

    Raises:
        ValueError: If the input is empty or contains non-finite values.
    """

    if log_prob.numel() == 0:
        raise ValueError("log_prob must not be empty.")
    if not torch.isfinite(log_prob).all():
        raise ValueError("log_prob contains NaN or infinity.")
    return -log_prob.mean()


def posterior_contraction(
    prior_std: torch.Tensor, posterior_std: torch.Tensor
) -> torch.Tensor:
    """Compute fractional standard-deviation reduction from prior to posterior."""

    if torch.any(prior_std <= 0) or torch.any(posterior_std < 0):
        raise ValueError("prior_std must be positive and posterior_std non-negative.")
    return 1.0 - posterior_std / prior_std


def calibration_loss(*_args: torch.Tensor, **_kwargs: torch.Tensor) -> torch.Tensor:
    """Reject calibration-as-a-training-loss for the proof of concept.

    Calibration is a held-out property. Optimizing an empirical coverage penalty
    on the training set can hide density misspecification and invalidate the
    later coverage test.
    """

    raise NotImplementedError(
        "Calibration is evaluated on held-out prior-predictive simulations; it "
        "is not used as a PoC training regularizer."
    )
