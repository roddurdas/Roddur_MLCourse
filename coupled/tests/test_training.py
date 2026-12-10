# ruff: noqa: E402 -- optional dependency must be checked before package imports.

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from coupled_retrieval.data.build_dataset import build_dataset
from coupled_retrieval.data.preprocessing import DatasetPreprocessor
from coupled_retrieval.models.mdn import MixtureDensityNetwork
from coupled_retrieval.reproducibility import seed_everything
from coupled_retrieval.training.trainer import TrainingSettings, train_mdn
from coupled_retrieval.validation.evaluate_poc import sample_mdn_posterior


@pytest.mark.slow
def test_tiny_cpu_training_is_finite_and_samples_physical_support() -> None:
    dataset = build_dataset(n_simulations=192, seed=19)
    preprocessor = DatasetPreprocessor.fit(dataset)
    train = preprocessor.transform_dataset(dataset, "train")
    validation = preprocessor.transform_dataset(dataset, "validation")
    test = preprocessor.transform_dataset(dataset, "test")
    seed_everything(19)
    model = MixtureDensityNetwork(
        n_wavelengths=dataset.wavelengths_um.size,
        n_components=2,
        d_summary=32,
        hidden_dim=32,
        dropout=0.0,
    )
    result = train_mdn(
        model,
        train,
        validation,
        TrainingSettings(batch_size=32, max_epochs=2, patience=2),
        seed=19,
        device="cpu",
    )
    assert len(result.history) == 2
    assert np.isfinite(result.best_validation_nll)
    samples, nll = sample_mdn_posterior(
        model,
        test,
        preprocessor.target_transform,
        n_samples=8,
        device="cpu",
    )
    assert samples.shape == (len(test.simulation_id), 8, 2)
    assert np.isfinite(nll)
    assert np.all((samples[..., 0] >= 0) & (samples[..., 0] <= 1))
    assert np.all((samples[..., 1] >= -6) & (samples[..., 1] <= -1))
