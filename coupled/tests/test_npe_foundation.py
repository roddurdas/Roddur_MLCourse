"""Tests for the post-gate NPE and coupled-parameter contracts."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from coupled_retrieval.models import npe_flow
from coupled_retrieval.models.coupled_posterior import (
    CHART_PARAMETER_NAMES,
    LATENT_PARAMETER_NAMES,
    PHYSICAL_PARAMETER_NAMES,
    CoupledInteriorAtmosphereRetriever,
    CoupledParameterTransform,
)
from coupled_retrieval.models.npe_flow import (
    MaskedObservationEncoder,
    NPEFlow,
    ObservationLayout,
    PackedObservationEncoder,
    SBIUnavailableError,
)


def _physical(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor(
        [
            0.20,
            0.50,
            0.29,
            0.01,
            0.89,
            0.05,
            0.02,
            0.01,
            0.03,
            800.0,
            0.01,
            1.0,
            0.01,
            2.0,
        ],
        dtype=dtype,
    )


def test_parameter_accounting_is_twelve_degrees_of_freedom() -> None:
    assert len(PHYSICAL_PARAMETER_NAMES) == 14
    assert len(CHART_PARAMETER_NAMES) == 12
    assert len(LATENT_PARAMETER_NAMES) == 12
    assert "mean_molecular_weight" not in LATENT_PARAMETER_NAMES


def test_coupled_transform_round_trip_and_simplex_closure() -> None:
    transform = CoupledParameterTransform().double()
    physical = torch.stack((_physical(), _physical() * 1.0))
    latent = transform.encode(physical)
    reconstructed = transform.decode(latent)
    assert latent.shape == (2, 12)
    assert reconstructed.shape == (2, 14)
    torch.testing.assert_close(reconstructed, physical, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(
        reconstructed[:, :4].sum(-1), torch.ones(2, dtype=torch.float64)
    )
    torch.testing.assert_close(
        reconstructed[:, 4:9].sum(-1), torch.ones(2, dtype=torch.float64)
    )


def test_analytic_forward_jacobian_matches_autograd() -> None:
    transform = CoupledParameterTransform().double()
    chart = transform.physical_to_chart(_physical()).detach().requires_grad_(True)
    jacobian = torch.autograd.functional.jacobian(transform.encode_chart, chart)
    sign, numerical_log_det = torch.linalg.slogdet(jacobian)
    analytic_log_det = transform.log_abs_det_jacobian_from_chart(chart)
    assert sign.abs() == 1
    torch.testing.assert_close(
        analytic_log_det, numerical_log_det, rtol=2e-10, atol=2e-10
    )


def test_invalid_simplex_is_rejected_instead_of_silently_renormalized() -> None:
    transform = CoupledParameterTransform().double()
    invalid = _physical()
    invalid[0] += 0.1
    with pytest.raises(ValueError, match="sum to one"):
        transform.encode(invalid)


def test_mean_molecular_weight_is_derived_from_closed_vmr() -> None:
    transform = CoupledParameterTransform().double()
    physical = _physical()
    mu = transform.mean_molecular_weight(physical)
    weights = torch.tensor(
        [
            0.85 * 2.01588 + 0.15 * 4.002602,
            18.01528,
            44.0095,
            16.0425,
            28.0134,
        ],
        dtype=torch.float64,
    )
    expected = (physical[4:9] * weights).sum()
    torch.testing.assert_close(mu, expected)
    assert 2.0 < float(mu) < 10.0


def test_observation_layout_round_trip_with_shared_wavelength_grid() -> None:
    layout = ObservationLayout(n_scalars=4, n_wavelengths=7)
    scalars = torch.randn(3, 4)
    wavelength = torch.linspace(0.6, 5.3, 7)
    depth = torch.randn(3, 7)
    uncertainty = torch.full((3, 7), 40.0)
    mask = torch.rand(3, 7) > 0.2
    packed = layout.pack(scalars, wavelength, depth, uncertainty, mask)
    unpacked = layout.unpack(packed)
    assert packed.shape == (3, layout.packed_size)
    torch.testing.assert_close(unpacked[0], scalars)
    torch.testing.assert_close(unpacked[1], wavelength.expand(3, -1))
    assert torch.equal(unpacked[-1], mask)


def test_masked_encoder_handles_missing_nan_bins_and_single_observations() -> None:
    torch.manual_seed(4)
    encoder = MaskedObservationEncoder(dropout=0.0).eval()
    scalars = torch.tensor([[2.5, 1.8, math.log(0.05), math.log(0.02)]])
    wavelength = torch.linspace(0.6, 5.3, 17)
    depth = torch.linspace(3_000.0, 3_100.0, 17).unsqueeze(0)
    uncertainty = torch.full_like(depth, 30.0)
    mask = torch.ones_like(depth, dtype=torch.bool)
    mask[:, (2, 9, 13)] = False
    depth[~mask] = torch.nan
    uncertainty[~mask] = torch.nan
    single = encoder(scalars, wavelength, depth, uncertainty, mask)
    repeated = encoder(
        scalars.repeat(3, 1),
        wavelength,
        depth.repeat(3, 1),
        uncertainty.repeat(3, 1),
        mask.repeat(3, 1),
    )
    assert single.shape == (1, 128)
    assert torch.isfinite(single).all()
    torch.testing.assert_close(single[0], repeated[0], rtol=2e-6, atol=2e-6)
    assert not any(isinstance(module, nn.BatchNorm1d) for module in encoder.modules())


def test_packed_encoder_matches_direct_encoder() -> None:
    layout = ObservationLayout(n_scalars=4, n_wavelengths=8)
    encoder = MaskedObservationEncoder(dropout=0.0).eval()
    adapter = PackedObservationEncoder(layout, encoder).eval()
    scalars = torch.ones(2, 4)
    wavelength = torch.linspace(1.0, 2.0, 8)
    depth = torch.full((2, 8), 3_000.0)
    uncertainty = torch.full((2, 8), 50.0)
    mask = torch.ones(2, 8, dtype=torch.bool)
    packed = layout.pack(scalars, wavelength, depth, uncertainty, mask)
    torch.testing.assert_close(
        adapter(packed), encoder(scalars, wavelength, depth, uncertainty, mask)
    )


def test_sbi_adapter_has_actionable_optional_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(npe_flow, "sbi_version", lambda: None)
    with pytest.raises(SBIUnavailableError, match="optional full dependency"):
        npe_flow.build_npe_c(object(), nn.Identity())


class _FakeInference:
    def __init__(self) -> None:
        self.proposals: list[object | None] = []

    def append_simulations(
        self, theta: torch.Tensor, x: torch.Tensor, *, proposal: object | None
    ) -> _FakeInference:
        self.proposals.append(proposal)
        return self


def test_sequential_round_requires_proposal_bookkeeping() -> None:
    flow = NPEFlow.__new__(NPEFlow)
    flow.inference = _FakeInference()
    flow.round_index = 0
    flow.density_estimator = None
    flow.posterior = None
    theta = torch.zeros(5, 12)
    observation = torch.zeros(5, 20)
    flow.append_simulations(theta, observation)
    with pytest.raises(ValueError, match="require the proposal"):
        flow.append_simulations(theta, observation)
    proposal = object()
    flow.append_simulations(theta, observation, proposal=proposal)
    assert flow.inference.proposals == [None, proposal]


class _FakePosterior:
    def sample(self, sample_shape: torch.Size, *, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*sample_shape, 12), dtype=x.dtype, device=x.device)

    def log_prob(self, theta: torch.Tensor, *, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(theta.shape[:-1], dtype=theta.dtype, device=theta.device)


def test_high_level_posterior_preserves_joint_draws_and_applies_jacobian() -> None:
    layout = ObservationLayout(n_wavelengths=6)
    retriever = CoupledInteriorAtmosphereRetriever(_FakePosterior(), layout)
    scalars = torch.tensor([[2.0, 1.7, math.log(0.05), math.log(0.02)]])
    wavelength = torch.linspace(0.8, 5.0, 6)
    depth = torch.full((1, 6), 3_000.0)
    uncertainty = torch.full((1, 6), 40.0)
    mask = torch.ones((1, 6), dtype=torch.bool)
    posterior = retriever.condition_raw(scalars, wavelength, depth, uncertainty, mask)
    samples = posterior.sample((11,))
    assert samples.physical.shape == (11, 14)
    assert samples.interior.fractions.data_ptr() == samples.physical[..., :4].data_ptr()
    assert samples.atmosphere.vmr.shape == (11, 5)
    assert samples.atmosphere.mean_molecular_weight_g_mol.shape == (11,)
    values = posterior.log_prob(samples.physical[:3])
    expected = retriever.transform.log_abs_det_jacobian(samples.physical[:3])
    torch.testing.assert_close(values, expected)
