"""Observation encoder for the analytic proof-of-concept retrieval."""

from __future__ import annotations

import torch
from torch import nn


class SummaryNetwork(nn.Module):
    """Compress mass/radius measurements and a spectrum into a summary vector.

    The scalar branch receives standardized ``M_obs``, ``R_obs``, and declared
    log fractional mass/radius precisions. The latter are constants in the
    fixed-error PoC; using truth-derived absolute errors as features would leak
    the latent mass and radius. The spectral branch receives four channels:
    standardized depth, standardized log uncertainty, validity mask, and
    normalized wavelength. Group normalization is used instead of batch
    normalization so a single observation has the same inference behavior as a
    large batch.

    Args:
        n_wavelengths: Fixed number of wavelength bins.
        d_summary: Output summary dimension.
        dropout: Fusion-layer dropout probability.
    """

    def __init__(
        self,
        n_wavelengths: int = 100,
        d_summary: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if n_wavelengths < 8:
            raise ValueError(f"n_wavelengths must be at least 8, got {n_wavelengths}.")
        if d_summary <= 0:
            raise ValueError(f"d_summary must be positive, got {d_summary}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.n_wavelengths = n_wavelengths
        self.d_summary = d_summary
        self.scalar_branch = nn.Sequential(
            nn.Linear(4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.spectrum_branch = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(32 + 64 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_summary),
        )

    def forward(self, scalars: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        """Encode a batch of observations.

        Args:
            scalars: Tensor of shape ``[batch, 4]``.
            spectrum: Tensor of shape ``[batch, 4, n_wavelengths]``.

        Returns:
            Summary tensor of shape ``[batch, d_summary]``.

        Raises:
            ValueError: If dimensions or feature sizes violate the contract.
        """

        if scalars.ndim != 2 or scalars.shape[1] != 4:
            raise ValueError(
                f"scalars must have shape [batch, 4], got {tuple(scalars.shape)}."
            )
        if spectrum.ndim != 3 or spectrum.shape[1:] != (4, self.n_wavelengths):
            raise ValueError(
                "spectrum must have shape "
                f"[batch, 4, {self.n_wavelengths}], got {tuple(spectrum.shape)}."
            )
        if scalars.shape[0] != spectrum.shape[0]:
            raise ValueError(
                "Scalar and spectrum batch sizes differ: "
                f"{scalars.shape[0]} != {spectrum.shape[0]}."
            )
        scalar_features = self.scalar_branch(scalars)
        spectral_map = self.spectrum_branch(spectrum)
        spectral_features = torch.cat(
            [spectral_map.mean(dim=-1), spectral_map.amax(dim=-1)], dim=-1
        )
        return self.fusion(torch.cat([scalar_features, spectral_features], dim=-1))


class AttentionSummaryNetwork(nn.Module):
    """Transformer ablation retained for post-gate experiments.

    This network is intentionally not used by the proof-of-concept gate. It is
    supplied so a future ablation can compare attention with the much smaller
    convolutional encoder under identical data and training budgets.

    Args:
        n_wavelengths: Fixed number of spectral bins.
        d_summary: Output summary dimension.
        d_model: Transformer token width.
        n_heads: Number of attention heads.
        n_layers: Number of encoder layers.
    """

    def __init__(
        self,
        n_wavelengths: int = 100,
        d_summary: int = 128,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.n_wavelengths = n_wavelengths
        self.input_projection = nn.Linear(4, d_model)
        self.position = nn.Parameter(torch.zeros(1, n_wavelengths, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.scalar = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 32))
        self.output = nn.Sequential(
            nn.Linear(d_model + 32, d_summary), nn.LayerNorm(d_summary)
        )

    def forward(self, scalars: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        """Encode observations using wavelength-wise self-attention."""

        if spectrum.ndim != 3 or spectrum.shape[1:] != (4, self.n_wavelengths):
            raise ValueError(
                f"Expected spectrum [batch, 4, {self.n_wavelengths}], "
                f"got {tuple(spectrum.shape)}."
            )
        tokens = self.input_projection(spectrum.transpose(1, 2)) + self.position
        encoded = self.encoder(tokens).mean(dim=1)
        return self.output(torch.cat([self.scalar(scalars), encoded], dim=-1))
