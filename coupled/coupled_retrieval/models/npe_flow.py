"""Post-gate observation encoder and optional :mod:`sbi` NPE-C adapter.

This module deliberately contains no substitute normalizing flow.  If the
optional ``sbi`` dependency is unavailable, the observation contracts remain
usable and the NPE constructor fails with an actionable error.  Silently
training a different estimator would invalidate comparisons with the declared
NPE-C/Zuko-NSF experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from typing import Any

import torch
from torch import nn


class SBIUnavailableError(ImportError):
    """Raised when an SBI-only operation is requested without ``sbi``."""


@dataclass(frozen=True)
class ObservationLayout:
    """Flat observation layout accepted by an ``sbi`` embedding network.

    The packed order is ``scalars, wavelength, depth, uncertainty, mask``.
    Sequences must be padded to ``n_wavelengths`` within one trained estimator;
    the mask identifies real bins, so observations may have different coverage.
    The scalar meanings are configured by the caller rather than hard-coded.
    """

    n_scalars: int = 4
    n_wavelengths: int = 100

    def __post_init__(self) -> None:
        if self.n_scalars <= 0:
            raise ValueError("n_scalars must be positive.")
        if self.n_wavelengths <= 0:
            raise ValueError("n_wavelengths must be positive.")

    @property
    def packed_size(self) -> int:
        """Number of values in one packed observation."""

        return self.n_scalars + 4 * self.n_wavelengths

    def pack(
        self,
        scalars: torch.Tensor,
        wavelengths_um: torch.Tensor,
        depths_ppm: torch.Tensor,
        uncertainties_ppm: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pack raw batched tensors without replacing masked non-finite values."""

        if scalars.ndim != 2 or scalars.shape[1] != self.n_scalars:
            raise ValueError(
                "scalars must have shape "
                f"[batch, {self.n_scalars}], got {tuple(scalars.shape)}."
            )
        batch = scalars.shape[0]
        wavelengths = self._broadcast_wavelengths(wavelengths_um, batch)
        expected = (batch, self.n_wavelengths)
        for name, values in (
            ("depths_ppm", depths_ppm),
            ("uncertainties_ppm", uncertainties_ppm),
            ("mask", mask),
        ):
            if values.shape != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {values.shape}."
                )
        common_dtype = scalars.dtype
        common_device = scalars.device
        return torch.cat(
            (
                scalars,
                wavelengths.to(device=common_device, dtype=common_dtype),
                depths_ppm.to(device=common_device, dtype=common_dtype),
                uncertainties_ppm.to(device=common_device, dtype=common_dtype),
                mask.to(device=common_device, dtype=common_dtype),
            ),
            dim=-1,
        )

    def unpack(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack a tensor produced by :meth:`pack`."""

        if packed.ndim != 2 or packed.shape[1] != self.packed_size:
            raise ValueError(
                f"packed must have shape [batch, {self.packed_size}], "
                f"got {tuple(packed.shape)}."
            )
        scalar_end = self.n_scalars
        wavelength_end = scalar_end + self.n_wavelengths
        depth_end = wavelength_end + self.n_wavelengths
        uncertainty_end = depth_end + self.n_wavelengths
        return (
            packed[:, :scalar_end],
            packed[:, scalar_end:wavelength_end],
            packed[:, wavelength_end:depth_end],
            packed[:, depth_end:uncertainty_end],
            packed[:, uncertainty_end:].to(dtype=torch.bool),
        )

    def _broadcast_wavelengths(
        self, wavelengths_um: torch.Tensor, batch: int
    ) -> torch.Tensor:
        if wavelengths_um.ndim == 1:
            if wavelengths_um.shape[0] != self.n_wavelengths:
                raise ValueError(
                    f"wavelengths_um must have {self.n_wavelengths} bins, "
                    f"got {wavelengths_um.shape[0]}."
                )
            return wavelengths_um.unsqueeze(0).expand(batch, -1)
        if wavelengths_um.shape != (batch, self.n_wavelengths):
            raise ValueError(
                "wavelengths_um must have shape "
                f"[{batch}, {self.n_wavelengths}], got {tuple(wavelengths_um.shape)}."
            )
        return wavelengths_um


class MaskedObservationEncoder(nn.Module):
    """Encode raw scalar measurements and a masked transmission spectrum.

    Normalization statistics are constructor inputs and are stored as buffers.
    This makes their train-only provenance explicit in a checkpoint.  GroupNorm
    and LayerNorm keep single-observation inference consistent with batches.

    The spectral encoder itself is length-agnostic.  ``sbi`` datasets still need
    a fixed padded length, represented by :class:`ObservationLayout`.
    """

    def __init__(
        self,
        n_scalars: int = 4,
        d_summary: int = 128,
        *,
        scalar_mean: torch.Tensor | None = None,
        scalar_scale: torch.Tensor | None = None,
        depth_center_ppm: float = 0.0,
        depth_scale_ppm: float = 1_000.0,
        log_uncertainty_mean: float = 3.5,
        log_uncertainty_scale: float = 1.0,
        log_wavelength_mean: float = 0.0,
        log_wavelength_scale: float = 1.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if n_scalars <= 0 or d_summary <= 0:
            raise ValueError("n_scalars and d_summary must be positive.")
        if depth_scale_ppm <= 0:
            raise ValueError("depth_scale_ppm must be positive.")
        if log_uncertainty_scale <= 0 or log_wavelength_scale <= 0:
            raise ValueError("Log-feature scales must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1).")

        mean = torch.zeros(n_scalars) if scalar_mean is None else scalar_mean
        scale = torch.ones(n_scalars) if scalar_scale is None else scalar_scale
        mean = torch.as_tensor(mean, dtype=torch.float32)
        scale = torch.as_tensor(scale, dtype=torch.float32)
        if mean.shape != (n_scalars,) or scale.shape != (n_scalars,):
            raise ValueError(f"Scalar statistics must both have shape ({n_scalars},).")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
            raise ValueError("Scalar normalization statistics must be finite.")
        if (scale <= 0).any():
            raise ValueError("scalar_scale must be strictly positive.")

        self.n_scalars = n_scalars
        self.d_summary = d_summary
        self.register_buffer("scalar_mean", mean.detach().clone())
        self.register_buffer("scalar_scale", scale.detach().clone())
        self.register_buffer("depth_center_ppm", torch.tensor(depth_center_ppm))
        self.register_buffer("depth_scale_ppm", torch.tensor(depth_scale_ppm))
        self.register_buffer("log_uncertainty_mean", torch.tensor(log_uncertainty_mean))
        self.register_buffer(
            "log_uncertainty_scale", torch.tensor(log_uncertainty_scale)
        )
        self.register_buffer("log_wavelength_mean", torch.tensor(log_wavelength_mean))
        self.register_buffer("log_wavelength_scale", torch.tensor(log_wavelength_scale))

        self.scalar_branch = nn.Sequential(
            nn.Linear(n_scalars, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.spectral_branch = nn.Sequential(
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
            nn.Linear(32 + 2 * 64, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, d_summary),
            nn.LayerNorm(d_summary),
        )

    def forward(
        self,
        scalars: torch.Tensor,
        wavelengths_um: torch.Tensor,
        depths_ppm: torch.Tensor,
        uncertainties_ppm: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return summaries of shape ``[batch, d_summary]``.

        Non-finite spectral values are allowed only where the supplied mask is
        false.  Non-positive wavelengths and uncertainties are masked as well.
        Every observation must retain at least one valid bin.
        """

        if scalars.ndim != 2 or scalars.shape[1] != self.n_scalars:
            raise ValueError(
                f"scalars must have shape [batch, {self.n_scalars}], "
                f"got {tuple(scalars.shape)}."
            )
        if not torch.isfinite(scalars).all():
            raise ValueError("Raw scalar observations must be finite.")
        batch = scalars.shape[0]
        if depths_ppm.ndim != 2:
            raise ValueError("depths_ppm must have shape [batch, wavelength].")
        expected = depths_ppm.shape
        if expected[0] != batch or expected[1] <= 0:
            raise ValueError("Spectral and scalar batch shapes are incompatible.")
        wavelengths = self._broadcast_wavelengths(wavelengths_um, expected)
        if uncertainties_ppm.shape != expected:
            raise ValueError("uncertainties_ppm must match depths_ppm shape.")
        if mask is None:
            supplied_mask = torch.ones_like(depths_ppm, dtype=torch.bool)
        else:
            if mask.shape != expected:
                raise ValueError("mask must match depths_ppm shape.")
            supplied_mask = mask.to(dtype=torch.bool)

        effective_mask = (
            supplied_mask
            & torch.isfinite(wavelengths)
            & (wavelengths > 0)
            & torch.isfinite(depths_ppm)
            & torch.isfinite(uncertainties_ppm)
            & (uncertainties_ppm > 0)
        )
        counts = effective_mask.sum(dim=-1)
        if (counts == 0).any():
            rows = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
            raise ValueError(f"Observations at batch rows {rows} have no valid bins.")

        safe_depth = torch.where(
            effective_mask, depths_ppm, torch.zeros_like(depths_ppm)
        )
        safe_uncertainty = torch.where(
            effective_mask, uncertainties_ppm, torch.ones_like(uncertainties_ppm)
        )
        safe_wavelength = torch.where(
            effective_mask, wavelengths, torch.ones_like(wavelengths)
        )
        channels = torch.stack(
            (
                (safe_depth - self.depth_center_ppm) / self.depth_scale_ppm,
                (torch.log(safe_uncertainty) - self.log_uncertainty_mean)
                / self.log_uncertainty_scale,
                (torch.log(safe_wavelength) - self.log_wavelength_mean)
                / self.log_wavelength_scale,
                effective_mask.to(dtype=depths_ppm.dtype),
            ),
            dim=1,
        )
        channels = channels * effective_mask[:, None, :]

        scalar_dtype = self.scalar_mean.dtype
        normalized_scalars = (
            scalars.to(dtype=scalar_dtype) - self.scalar_mean
        ) / self.scalar_scale
        spectral_map = self.spectral_branch(channels.to(dtype=scalar_dtype))
        expanded_mask = effective_mask[:, None, :]
        masked_sum = (spectral_map * expanded_mask).sum(dim=-1)
        masked_mean = masked_sum / counts[:, None].to(dtype=spectral_map.dtype)
        masked_max = spectral_map.masked_fill(~expanded_mask, -torch.inf).amax(dim=-1)
        return self.fusion(
            torch.cat(
                (self.scalar_branch(normalized_scalars), masked_mean, masked_max), -1
            )
        )

    @staticmethod
    def _broadcast_wavelengths(
        wavelengths_um: torch.Tensor, expected: torch.Size
    ) -> torch.Tensor:
        if wavelengths_um.ndim == 1:
            if wavelengths_um.shape[0] != expected[1]:
                raise ValueError("One-dimensional wavelengths do not match depth bins.")
            return wavelengths_um.unsqueeze(0).expand(expected[0], -1)
        if wavelengths_um.shape != expected:
            raise ValueError("wavelengths_um must be [wavelength] or match depths_ppm.")
        return wavelengths_um


class PackedObservationEncoder(nn.Module):
    """Adapt :class:`MaskedObservationEncoder` to the single-tensor SBI API."""

    def __init__(
        self, layout: ObservationLayout, encoder: MaskedObservationEncoder
    ) -> None:
        super().__init__()
        if encoder.n_scalars != layout.n_scalars:
            raise ValueError("Encoder and observation layout scalar counts differ.")
        self.layout = layout
        self.encoder = encoder

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack raw inputs and apply the mask-aware encoder."""

        return self.encoder(*self.layout.unpack(packed))


@dataclass(frozen=True)
class NPEBackendConfig:
    """Configuration for the tested ``sbi 0.27`` NPE-C/Zuko-NSF API."""

    model: str = "zuko_nsf"
    hidden_features: int = 256
    num_transforms: int = 8
    num_bins: int = 10
    device: str = "cpu"
    show_progress_bars: bool = True

    def __post_init__(self) -> None:
        if self.model != "zuko_nsf":
            raise ValueError("The declared full-model backend is exactly 'zuko_nsf'.")
        if self.hidden_features <= 0 or self.num_transforms <= 0 or self.num_bins < 2:
            raise ValueError("Invalid NSF architecture dimensions.")


def sbi_version() -> str | None:
    """Return the installed SBI version without importing the package."""

    try:
        return metadata.version("sbi")
    except metadata.PackageNotFoundError:
        return None


def build_npe_c(
    prior: Any,
    embedding_net: nn.Module,
    config: NPEBackendConfig | None = None,
) -> Any:
    """Construct an ``sbi.inference.NPE_C`` trainer lazily.

    The returned trainer follows the 0.27 API.  Parameter targets are already
    unconstrained by ``CoupledParameterTransform``; SBI performs its usual
    train-set standardization, while raw observations are normalized inside the
    supplied embedding network.
    """

    version = sbi_version()
    if version is None:
        raise SBIUnavailableError(
            "NPE-C requires the optional full dependency: install "
            "'coupled-retrieval[full]' with the tested sbi 0.27 series."
        )
    if tuple(int(part) for part in version.split(".")[:2]) != (0, 27):
        raise RuntimeError(
            f"This adapter targets sbi 0.27.x, but version {version!r} is installed."
        )

    from sbi.inference import NPE_C
    from sbi.neural_nets import posterior_nn

    settings = NPEBackendConfig() if config is None else config
    estimator_builder = posterior_nn(
        model=settings.model,
        hidden_features=settings.hidden_features,
        num_transforms=settings.num_transforms,
        num_bins=settings.num_bins,
        embedding_net=embedding_net,
        z_score_theta="independent",
        z_score_x="none",
    )
    return NPE_C(
        prior=prior,
        density_estimator=estimator_builder,
        device=settings.device,
        show_progress_bars=settings.show_progress_bars,
    )


class NPEFlow:
    """Thin stateful wrapper around the current NPE-C training contract.

    This class records simulations and delegates optimization to SBI.  It does
    not label an untrained estimator as a posterior, and it requires the actual
    proposal object after round zero so NPE-C can correct proposal mismatch.
    """

    def __init__(
        self,
        prior: Any,
        embedding_net: nn.Module,
        config: NPEBackendConfig | None = None,
    ) -> None:
        self.inference = build_npe_c(prior, embedding_net, config)
        self.round_index = 0
        self.density_estimator: Any | None = None
        self.posterior: Any | None = None

    def append_simulations(
        self,
        theta: torch.Tensor,
        packed_observations: torch.Tensor,
        *,
        proposal: Any | None = None,
    ) -> NPEFlow:
        """Append one round, enforcing proposal bookkeeping after round zero."""

        if theta.ndim != 2 or theta.shape[1] != 12:
            raise ValueError(
                f"theta must have shape [N, 12], got {tuple(theta.shape)}."
            )
        if (
            packed_observations.ndim != 2
            or packed_observations.shape[0] != theta.shape[0]
        ):
            raise ValueError("Observations must be a 2-D tensor aligned with theta.")
        if self.round_index > 0 and proposal is None:
            raise ValueError(
                "Sequential NPE-C rounds require the proposal passed to "
                "append_simulations(..., proposal=proposal)."
            )
        self.inference.append_simulations(theta, packed_observations, proposal=proposal)
        self.round_index += 1
        self.posterior = None
        return self

    def train(self, **training_kwargs: Any) -> Any:
        """Train on appended simulations and return SBI's density estimator."""

        if self.round_index == 0:
            raise RuntimeError("Append simulations before requesting NPE training.")
        self.density_estimator = self.inference.train(**training_kwargs)
        self.posterior = None
        return self.density_estimator

    def build_posterior(self) -> Any:
        """Build a posterior only after SBI has returned a trained estimator."""

        if self.density_estimator is None:
            raise RuntimeError(
                "Train the density estimator before building a posterior."
            )
        self.posterior = self.inference.build_posterior(self.density_estimator)
        return self.posterior
