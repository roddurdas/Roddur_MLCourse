"""Full-covariance Gaussian mixture posterior for the two-parameter PoC."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal
from torch.nn import functional as functional

from coupled_retrieval.models.summary_network import SummaryNetwork


@dataclass(frozen=True)
class MDNParameters:
    """Stable parameterization of a batch of two-dimensional mixtures."""

    logits: torch.Tensor
    means: torch.Tensor
    scale_tril: torch.Tensor


class MixtureDensityNetwork(nn.Module):
    """Conditional five-component full-covariance Gaussian mixture.

    The density is defined in the standardized unconstrained target coordinates
    produced by :class:`~coupled_retrieval.data.preprocessing.TargetTransform`.

    Args:
        n_wavelengths: Number of fixed spectral bins.
        n_components: Gaussian mixture component count.
        d_summary: Observation-encoder output dimension.
        hidden_dim: MDN head hidden width.
        dropout: Encoder/head dropout probability.
        min_scale: Positive floor for Cholesky diagonal entries.
    """

    n_targets = 2

    def __init__(
        self,
        n_wavelengths: int = 100,
        n_components: int = 5,
        d_summary: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.05,
        min_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        if n_components <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}.")
        if min_scale <= 0:
            raise ValueError(f"min_scale must be positive, got {min_scale}.")
        self.n_wavelengths = n_wavelengths
        self.n_components = n_components
        self.min_scale = min_scale
        self.encoder = SummaryNetwork(n_wavelengths, d_summary, dropout)
        # Per component: mixture logit, two means, and three lower-triangular
        # parameters for a 2x2 covariance factor.
        values_per_component = 1 + self.n_targets + 3
        self.head = nn.Sequential(
            nn.Linear(d_summary, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_components * values_per_component),
        )

    def parameters_for(
        self, scalars: torch.Tensor, spectrum: torch.Tensor
    ) -> MDNParameters:
        """Return normalized-shape distribution parameters for observations."""

        summary = self.encoder(scalars, spectrum)
        batch_size = summary.shape[0]
        raw = self.head(summary).reshape(batch_size, self.n_components, 6)
        logits = raw[..., 0]
        means = raw[..., 1:3]
        diagonal = functional.softplus(raw[..., (3, 5)]) + self.min_scale
        scale_tril = torch.zeros(
            batch_size,
            self.n_components,
            self.n_targets,
            self.n_targets,
            dtype=raw.dtype,
            device=raw.device,
        )
        scale_tril[..., 0, 0] = diagonal[..., 0]
        scale_tril[..., 1, 0] = raw[..., 4]
        scale_tril[..., 1, 1] = diagonal[..., 1]
        return MDNParameters(logits=logits, means=means, scale_tril=scale_tril)

    @staticmethod
    def distribution(parameters: MDNParameters) -> MixtureSameFamily:
        """Build a PyTorch mixture distribution from predicted parameters."""

        components = MultivariateNormal(
            loc=parameters.means, scale_tril=parameters.scale_tril
        )
        return MixtureSameFamily(Categorical(logits=parameters.logits), components)

    def log_prob(
        self,
        targets: torch.Tensor,
        scalars: torch.Tensor,
        spectrum: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate conditional log density for one target per observation.

        Args:
            targets: Standardized unconstrained coordinates, shape ``[batch, 2]``.
            scalars: Standardized scalar observations, shape ``[batch, 4]``.
            spectrum: Four spectral channels, shape ``[batch, 4, wavelength]``.

        Returns:
            One log-density value per batch element.
        """

        if targets.ndim != 2 or targets.shape[1] != self.n_targets:
            raise ValueError(
                f"targets must have shape [batch, 2], got {tuple(targets.shape)}."
            )
        return self.distribution(self.parameters_for(scalars, spectrum)).log_prob(
            targets
        )

    @torch.no_grad()
    def sample(
        self,
        scalars: torch.Tensor,
        spectrum: torch.Tensor,
        n_samples: int = 1000,
    ) -> torch.Tensor:
        """Draw conditional samples with shape ``[batch, samples, 2]``."""

        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}.")
        draws = self.distribution(self.parameters_for(scalars, spectrum)).sample(
            (n_samples,)
        )
        return draws.transpose(0, 1)

    @torch.no_grad()
    def mixture_moments(
        self, scalars: torch.Tensor, spectrum: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return conditional mixture mean and marginal variance."""

        values = self.parameters_for(scalars, spectrum)
        weights = torch.softmax(values.logits, dim=-1)
        mean = torch.sum(weights[..., None] * values.means, dim=1)
        covariance = values.scale_tril @ values.scale_tril.transpose(-1, -2)
        second_moment = torch.sum(
            weights[..., None, None]
            * (covariance + values.means[..., :, None] * values.means[..., None, :]),
            dim=1,
        )
        variance = torch.diagonal(second_moment, dim1=-2, dim2=-1) - mean.square()
        return mean, variance.clamp_min(0.0)
