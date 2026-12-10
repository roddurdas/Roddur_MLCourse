"""Physical parameter geometry and a high-level coupled posterior interface.

The neural density lives in a 12-dimensional Euclidean coordinate system.  For
scientific output we expand that vector to fourteen named physical values: four
interior fractions, five atmospheric volume-mixing fractions, and five scalar
parameters.  Each composition block has one exact closure constraint, so this
representation has twelve—not fourteen—degrees of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from coupled_retrieval.models.npe_flow import ObservationLayout

INTERIOR_COMPONENTS = ("iron", "rock", "water", "hhe")
ATMOSPHERE_COMPONENTS = ("h2he", "h2o", "co2", "ch4", "n2")
SCALAR_NAMES = (
    "temperature_k",
    "kappa_ir_cm2_g",
    "gamma_visible_ir",
    "cloud_pressure_bar",
    "reference_radius_rearth",
)
PHYSICAL_PARAMETER_NAMES = tuple(
    [f"f_{name}" for name in INTERIOR_COMPONENTS]
    + [f"x_{name}" for name in ATMOSPHERE_COMPONENTS]
    + list(SCALAR_NAMES)
)
CHART_PARAMETER_NAMES = (
    "solid_iron_fraction",
    "solid_rock_fraction",
    "f_hhe",
    "x_h2o",
    "x_co2",
    "x_ch4",
    "x_n2",
    *SCALAR_NAMES,
)
LATENT_PARAMETER_NAMES = (
    "ln_solid_iron_over_water",
    "ln_solid_rock_over_water",
    "u_log_f_hhe",
    "ln_x_h2o_over_h2he",
    "ln_x_co2_over_h2he",
    "ln_x_ch4_over_h2he",
    "ln_x_n2_over_h2he",
    "u_temperature",
    "u_log_kappa_ir",
    "u_log_gamma",
    "u_log_cloud_pressure",
    "u_reference_radius",
)


def _require_last_dimension(values: torch.Tensor, size: int, name: str) -> None:
    if values.ndim == 0 or values.shape[-1] != size:
        raise ValueError(
            f"{name} must end in dimension {size}, got {tuple(values.shape)}."
        )
    if not values.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype.")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")


class CoupledParameterTransform(nn.Module):
    """Invert the constrained physical parameter geometry exactly.

    Density values are defined with respect to the explicit 12-D chart named by
    :data:`CHART_PARAMETER_NAMES`.  The solid chart stores iron and rock shares
    conditional on the non-H/He mass; water is their residual.  The atmospheric
    chart stores four trace VMRs; background H2/He is the residual.  Additive
    log-ratio (ALR) maps are used for both simplexes.

    Positive scalars spanning decades use a log-then-bounded-logit map.  The
    returned Jacobian includes both the logarithm and bounded-logit derivatives.
    All supports are open, as required by a bijection to the real line.
    """

    physical_dimension = 14
    chart_dimension = 12
    latent_dimension = 12

    def __init__(
        self,
        *,
        f_hhe_bounds: tuple[float, float] = (1.0e-4, 0.20),
        scalar_lower: tuple[float, ...] = (200.0, 1.0e-4, 0.05, 1.0e-6, 0.8),
        scalar_upper: tuple[float, ...] = (2500.0, 1.0, 20.0, 100.0, 4.0),
        scalar_log_scale: tuple[bool, ...] = (False, True, True, True, False),
        closure_tolerance: float = 2.0e-5,
    ) -> None:
        super().__init__()
        if len(scalar_lower) != 5 or len(scalar_upper) != 5:
            raise ValueError("Exactly five scalar lower and upper bounds are required.")
        if len(scalar_log_scale) != 5:
            raise ValueError("scalar_log_scale must contain five flags.")
        lower = torch.tensor(scalar_lower, dtype=torch.float32)
        upper = torch.tensor(scalar_upper, dtype=torch.float32)
        if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
            raise ValueError("Scalar bounds must be finite.")
        if (lower >= upper).any():
            raise ValueError("Every scalar lower bound must be below its upper bound.")
        log_mask = torch.tensor(scalar_log_scale, dtype=torch.bool)
        if (lower[log_mask] <= 0).any():
            raise ValueError("Log-scaled scalar bounds must be positive.")
        if not 0 < f_hhe_bounds[0] < f_hhe_bounds[1] < 1:
            raise ValueError("f_hhe_bounds must lie strictly inside (0, 1).")
        if closure_tolerance <= 0:
            raise ValueError("closure_tolerance must be positive.")
        self.register_buffer("f_hhe_bounds", torch.tensor(f_hhe_bounds))
        self.register_buffer("scalar_lower", lower)
        self.register_buffer("scalar_upper", upper)
        self.register_buffer("scalar_log_scale", log_mask)
        self.closure_tolerance = closure_tolerance

    def physical_to_chart(self, physical: torch.Tensor) -> torch.Tensor:
        """Convert expanded physical values to the independent physical chart."""

        _require_last_dimension(physical, self.physical_dimension, "physical")
        interior = physical[..., :4]
        atmosphere = physical[..., 4:9]
        scalars = physical[..., 9:]
        self._validate_simplex(interior, "interior fractions")
        self._validate_simplex(atmosphere, "atmospheric VMRs")
        self._validate_bounded(
            interior[..., 3:4],
            self.f_hhe_bounds[:1],
            self.f_hhe_bounds[1:],
            torch.ones(1, dtype=torch.bool, device=physical.device),
            "f_hhe",
        )
        self._validate_bounded(
            scalars,
            self.scalar_lower,
            self.scalar_upper,
            self.scalar_log_scale,
            "physical scalars",
        )
        solid = interior[..., :3] / (1.0 - interior[..., 3:4])
        return torch.cat(
            (
                solid[..., :2],
                interior[..., 3:4],
                atmosphere[..., 1:],
                scalars,
            ),
            dim=-1,
        )

    def chart_to_physical(self, chart: torch.Tensor) -> torch.Tensor:
        """Expand an independent physical chart to closed composition vectors."""

        self._validate_chart(chart)
        solid_iron = chart[..., 0:1]
        solid_rock = chart[..., 1:2]
        solid_water = 1.0 - solid_iron - solid_rock
        solid = torch.cat((solid_iron, solid_rock, solid_water), dim=-1)
        f_hhe = chart[..., 2:3]
        interior = torch.cat(((1.0 - f_hhe) * solid, f_hhe), dim=-1)

        traces = chart[..., 3:7]
        background = 1.0 - traces.sum(dim=-1, keepdim=True)
        atmosphere = torch.cat((background, traces), dim=-1)
        return torch.cat((interior, atmosphere, chart[..., 7:]), dim=-1)

    def encode_chart(self, chart: torch.Tensor) -> torch.Tensor:
        """Map the physical chart to twelve unconstrained flow coordinates."""

        self._validate_chart(chart)
        solid_water = 1.0 - chart[..., 0] - chart[..., 1]
        solid_alr = torch.stack(
            (
                torch.log(chart[..., 0] / solid_water),
                torch.log(chart[..., 1] / solid_water),
            ),
            dim=-1,
        )
        f_hhe = self._bounded_encode(
            chart[..., 2:3],
            self.f_hhe_bounds[:1],
            self.f_hhe_bounds[1:],
            torch.ones(1, dtype=torch.bool, device=chart.device),
        )
        traces = chart[..., 3:7]
        background = 1.0 - traces.sum(dim=-1, keepdim=True)
        atmosphere_alr = torch.log(traces / background)
        scalar_latent = self._bounded_encode(
            chart[..., 7:],
            self.scalar_lower,
            self.scalar_upper,
            self.scalar_log_scale,
        )
        return torch.cat((solid_alr, f_hhe, atmosphere_alr, scalar_latent), dim=-1)

    def decode_chart(self, latent: torch.Tensor) -> torch.Tensor:
        """Map unconstrained flow coordinates to the independent physical chart."""

        _require_last_dimension(latent, self.latent_dimension, "latent")
        zero = torch.zeros_like(latent[..., :1])
        solid = torch.softmax(torch.cat((latent[..., :2], zero), dim=-1), dim=-1)
        f_hhe = self._bounded_decode(
            latent[..., 2:3],
            self.f_hhe_bounds[:1],
            self.f_hhe_bounds[1:],
            torch.ones(1, dtype=torch.bool, device=latent.device),
        )
        atmosphere = torch.softmax(torch.cat((zero, latent[..., 3:7]), dim=-1), dim=-1)
        scalars = self._bounded_decode(
            latent[..., 7:],
            self.scalar_lower,
            self.scalar_upper,
            self.scalar_log_scale,
        )
        return torch.cat((solid[..., :2], f_hhe, atmosphere[..., 1:], scalars), -1)

    def encode(self, physical: torch.Tensor) -> torch.Tensor:
        """Map expanded physical parameters to unconstrained coordinates."""

        return self.encode_chart(self.physical_to_chart(physical))

    forward = encode

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Map unconstrained coordinates to fourteen physical output values."""

        return self.chart_to_physical(self.decode_chart(latent))

    def log_abs_det_jacobian(self, physical: torch.Tensor) -> torch.Tensor:
        """Return ``log |d latent / d chart|`` for each physical sample."""

        return self.log_abs_det_jacobian_from_chart(self.physical_to_chart(physical))

    def log_abs_det_jacobian_from_chart(self, chart: torch.Tensor) -> torch.Tensor:
        """Return the forward Jacobian under the documented 12-D chart measure."""

        self._validate_chart(chart)
        solid_water = 1.0 - chart[..., 0] - chart[..., 1]
        solid_log_det = -(
            torch.log(chart[..., 0]) + torch.log(chart[..., 1]) + torch.log(solid_water)
        )
        f_hhe_log_det = self._bounded_log_det(
            chart[..., 2:3],
            self.f_hhe_bounds[:1],
            self.f_hhe_bounds[1:],
            torch.ones(1, dtype=torch.bool, device=chart.device),
        ).sum(dim=-1)
        traces = chart[..., 3:7]
        background = 1.0 - traces.sum(dim=-1)
        atmosphere_log_det = -torch.log(traces).sum(dim=-1) - torch.log(background)
        scalar_log_det = self._bounded_log_det(
            chart[..., 7:],
            self.scalar_lower,
            self.scalar_upper,
            self.scalar_log_scale,
        ).sum(dim=-1)
        return solid_log_det + f_hhe_log_det + atmosphere_log_det + scalar_log_det

    def physical_log_prob(
        self, latent_log_prob: torch.Tensor, physical: torch.Tensor
    ) -> torch.Tensor:
        """Convert a latent density to the declared physical-chart density."""

        jacobian = self.log_abs_det_jacobian(physical)
        try:
            return latent_log_prob + jacobian
        except RuntimeError as error:
            raise ValueError(
                "latent_log_prob cannot broadcast over the physical sample shape."
            ) from error

    def mean_molecular_weight(self, physical: torch.Tensor) -> torch.Tensor:
        """Derive atmospheric mean molecular weight in g/mol from VMRs.

        The background pseudo-component is resolved into 85% H2 and 15% He by
        number.  It is never an independently inferred molecular-weight target.
        """

        self.physical_to_chart(physical)  # Full support validation.
        molecular_weights = physical.new_tensor(
            [
                0.85 * 2.01588 + 0.15 * 4.002602,
                18.01528,
                44.0095,
                16.0425,
                28.0134,
            ]
        )
        return (physical[..., 4:9] * molecular_weights).sum(dim=-1)

    def _validate_chart(self, chart: torch.Tensor) -> None:
        _require_last_dimension(chart, self.chart_dimension, "chart")
        if (chart[..., :2] <= 0).any() or (chart[..., :2].sum(dim=-1) >= 1).any():
            raise ValueError("Solid chart values must be positive and sum below one.")
        if (chart[..., 3:7] <= 0).any() or (chart[..., 3:7].sum(dim=-1) >= 1).any():
            raise ValueError("Trace VMRs must be positive and sum below one.")
        self._validate_bounded(
            chart[..., 2:3],
            self.f_hhe_bounds[:1],
            self.f_hhe_bounds[1:],
            torch.ones(1, dtype=torch.bool, device=chart.device),
            "f_hhe",
        )
        self._validate_bounded(
            chart[..., 7:],
            self.scalar_lower,
            self.scalar_upper,
            self.scalar_log_scale,
            "physical scalars",
        )

    def _validate_simplex(self, values: torch.Tensor, name: str) -> None:
        if (values <= 0).any():
            raise ValueError(f"{name} must be strictly positive.")
        error = torch.abs(values.sum(dim=-1) - 1.0)
        if (error > self.closure_tolerance).any():
            maximum = float(error.max().detach().cpu())
            raise ValueError(
                f"{name} must sum to one within {self.closure_tolerance}; "
                f"maximum closure error was {maximum:.3g}."
            )

    @staticmethod
    def _validate_bounded(
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        log_mask: torch.Tensor,
        name: str,
    ) -> None:
        lower = lower.to(device=values.device, dtype=values.dtype)
        upper = upper.to(device=values.device, dtype=values.dtype)
        log_mask = log_mask.to(device=values.device)
        if ((values <= lower) | (values >= upper)).any():
            raise ValueError(f"{name} lies outside its open configured support.")
        if (values[..., log_mask] <= 0).any():
            raise ValueError(f"Log-scaled entries in {name} must be positive.")

    @staticmethod
    def _bounded_encode(
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        log_mask: torch.Tensor,
    ) -> torch.Tensor:
        lower = lower.to(device=values.device, dtype=values.dtype)
        upper = upper.to(device=values.device, dtype=values.dtype)
        log_mask = log_mask.to(device=values.device)
        base = torch.where(log_mask, torch.log(values), values)
        base_lower = torch.where(log_mask, torch.log(lower), lower)
        base_upper = torch.where(log_mask, torch.log(upper), upper)
        fraction = (base - base_lower) / (base_upper - base_lower)
        return torch.log(fraction) - torch.log1p(-fraction)

    @staticmethod
    def _bounded_decode(
        latent: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        log_mask: torch.Tensor,
    ) -> torch.Tensor:
        lower = lower.to(device=latent.device, dtype=latent.dtype)
        upper = upper.to(device=latent.device, dtype=latent.dtype)
        log_mask = log_mask.to(device=latent.device)
        base_lower = torch.where(log_mask, torch.log(lower), lower)
        base_upper = torch.where(log_mask, torch.log(upper), upper)
        base = base_lower + (base_upper - base_lower) * torch.sigmoid(latent)
        return torch.where(log_mask, torch.exp(base), base)

    @staticmethod
    def _bounded_log_det(
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
        log_mask: torch.Tensor,
    ) -> torch.Tensor:
        lower = lower.to(device=values.device, dtype=values.dtype)
        upper = upper.to(device=values.device, dtype=values.dtype)
        log_mask = log_mask.to(device=values.device)
        base = torch.where(log_mask, torch.log(values), values)
        base_lower = torch.where(log_mask, torch.log(lower), lower)
        base_upper = torch.where(log_mask, torch.log(upper), upper)
        width = base_upper - base_lower
        fraction = (base - base_lower) / width
        result = -torch.log(width) - torch.log(fraction) - torch.log1p(-fraction)
        return result - torch.where(
            log_mask, torch.log(values), torch.zeros_like(values)
        )


@dataclass(frozen=True)
class InteriorPosteriorSamples:
    """Interior-composition view of joint posterior samples."""

    fractions: torch.Tensor


@dataclass(frozen=True)
class AtmospherePosteriorSamples:
    """Atmospheric-composition and structure view of joint posterior samples."""

    vmr: torch.Tensor
    scalars: torch.Tensor
    mean_molecular_weight_g_mol: torch.Tensor


@dataclass(frozen=True)
class CoupledPosteriorSamples:
    """Correlated physical draws with modular interior and atmosphere views."""

    physical: torch.Tensor
    interior: InteriorPosteriorSamples
    atmosphere: AtmospherePosteriorSamples


class ConditionedCoupledPosterior:
    """Physical-space view of one SBI posterior conditioned on packed data."""

    def __init__(
        self,
        latent_posterior: Any,
        observation: torch.Tensor,
        transform: CoupledParameterTransform,
    ) -> None:
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)
        if observation.ndim != 2 or observation.shape[0] != 1:
            raise ValueError("Condition on exactly one packed observation.")
        self.latent_posterior = latent_posterior
        self.observation = observation
        self.transform = transform

    @torch.no_grad()
    def sample(
        self, sample_shape: torch.Size | tuple[int, ...]
    ) -> CoupledPosteriorSamples:
        """Draw joint samples and retain their interior-atmosphere correlations."""

        shape = torch.Size(sample_shape)
        if len(shape) == 0 or any(size <= 0 for size in shape):
            raise ValueError("sample_shape must contain positive dimensions.")
        latent = self.latent_posterior.sample(shape, x=self.observation)
        _require_last_dimension(latent, self.transform.latent_dimension, "latent draws")
        physical = self.transform.decode(latent)
        return self._split(physical)

    def log_prob(self, physical: torch.Tensor) -> torch.Tensor:
        """Evaluate density with respect to the documented physical chart."""

        latent = self.transform.encode(physical)
        latent_log_prob = self.latent_posterior.log_prob(latent, x=self.observation)
        return self.transform.physical_log_prob(latent_log_prob, physical)

    def _split(self, physical: torch.Tensor) -> CoupledPosteriorSamples:
        return CoupledPosteriorSamples(
            physical=physical,
            interior=InteriorPosteriorSamples(fractions=physical[..., :4]),
            atmosphere=AtmospherePosteriorSamples(
                vmr=physical[..., 4:9],
                scalars=physical[..., 9:],
                mean_molecular_weight_g_mol=self.transform.mean_molecular_weight(
                    physical
                ),
            ),
        )


class CoupledInteriorAtmosphereRetriever:
    """Bind a trained latent posterior to raw or pre-packed observations.

    Construction does not imply that training or validation has occurred.  A
    caller must explicitly supply the posterior returned by
    ``NPEFlow.build_posterior()`` (or a protocol-compatible validated backend).
    """

    def __init__(
        self,
        latent_posterior: Any,
        observation_layout: ObservationLayout,
        transform: CoupledParameterTransform | None = None,
    ) -> None:
        self.latent_posterior = latent_posterior
        self.observation_layout = observation_layout
        self.transform = CoupledParameterTransform() if transform is None else transform

    def condition_packed(
        self, observation: torch.Tensor
    ) -> ConditionedCoupledPosterior:
        """Condition the retriever on one packed observation."""

        if observation.shape[-1] != self.observation_layout.packed_size:
            raise ValueError(
                "Packed observation size does not match the configured layout."
            )
        return ConditionedCoupledPosterior(
            self.latent_posterior, observation, self.transform
        )

    def condition_raw(
        self,
        scalars: torch.Tensor,
        wavelengths_um: torch.Tensor,
        depths_ppm: torch.Tensor,
        uncertainties_ppm: torch.Tensor,
        mask: torch.Tensor,
    ) -> ConditionedCoupledPosterior:
        """Pack and condition on one raw mass/radius/spectrum observation."""

        packed = self.observation_layout.pack(
            scalars, wavelengths_um, depths_ppm, uncertainties_ppm, mask
        )
        return self.condition_packed(packed)
