# ruff: noqa: E402 -- optional dependency must be checked before package imports.

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from coupled_retrieval.models.mdn import MixtureDensityNetwork


def _batch(batch_size: int = 7, wavelengths: int = 24):
    generator = torch.Generator().manual_seed(11)
    scalars = torch.randn(batch_size, 4, generator=generator)
    spectrum = torch.randn(batch_size, 4, wavelengths, generator=generator)
    targets = torch.randn(batch_size, 2, generator=generator)
    return scalars, spectrum, targets


def test_mdn_shapes_finite_density_and_positive_cholesky() -> None:
    scalars, spectrum, targets = _batch()
    model = MixtureDensityNetwork(n_wavelengths=24, n_components=5)
    parameters = model.parameters_for(scalars, spectrum)
    assert parameters.logits.shape == (7, 5)
    assert parameters.means.shape == (7, 5, 2)
    assert parameters.scale_tril.shape == (7, 5, 2, 2)
    assert torch.all(torch.diagonal(parameters.scale_tril, dim1=-2, dim2=-1) > 0)
    log_probability = model.log_prob(targets, scalars, spectrum)
    assert log_probability.shape == (7,)
    assert torch.isfinite(log_probability).all()


def test_mdn_samples_have_requested_shape() -> None:
    scalars, spectrum, _ = _batch(batch_size=3)
    model = MixtureDensityNetwork(n_wavelengths=24, n_components=5)
    samples = model.sample(scalars, spectrum, n_samples=19)
    assert samples.shape == (3, 19, 2)
    assert torch.isfinite(samples).all()


def test_mdn_has_finite_gradients() -> None:
    scalars, spectrum, targets = _batch()
    model = MixtureDensityNetwork(n_wavelengths=24, n_components=3)
    loss = -model.log_prob(targets, scalars, spectrum).mean()
    loss.backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_summary_network_rejects_wrong_feature_contract() -> None:
    model = MixtureDensityNetwork(n_wavelengths=24)
    with pytest.raises(ValueError, match="shape"):
        model.parameters_for(torch.zeros(2, 2), torch.zeros(2, 4, 24))
