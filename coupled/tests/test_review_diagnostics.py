"""Controls for the paired calibration classifier."""

import importlib
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest


def test_paired_classifier_null_and_a_deliberately_wrong_posterior(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    analysis = importlib.import_module("review_analysis")
    rng = np.random.default_rng(677)
    x = rng.uniform(size=(2000, 1))
    truth = x + 0.01 * rng.normal(size=(2000, 1))
    null = analysis.joint_classifier_check(truth[:, None, :], truth, x)
    assert null["accuracy"] == 0.5
    assert null["paired_permutation_pvalue"] == 1.0
    assert null["classifier_train_cases"] == 1400
    assert null["classifier_test_cases"] == 600
    wrong = analysis.joint_classifier_check((1 - truth)[:, None, :], truth, x)
    assert wrong["reject_familywise_05"]
    assert wrong["accuracy"] > 0.75


@pytest.mark.skipif(shutil.which("g++") is None, reason="C++ compiler unavailable")
def test_compiled_reference_can_be_checkpointed_without_serializing_ctypes(
    monkeypatch, tmp_path
):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    reference = importlib.import_module("refine_review_reference")
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    (tmp_path / "source").mkdir()
    from coupled_retrieval.data.review_model import (
        accepted_prior,
        analytic_depth,
        decode,
    )

    unit = accepted_prior(1, 417)[0]
    wave = np.geomspace(0.6, 5.3, 100)
    physics = decode(unit)
    observation = np.r_[
        physics["mass"][0], physics["radius"][0], analytic_depth(unit, wave)[0]
    ]
    likelihood = reference.CompiledLikelihood(
        observation, wave, np.eye(100), np.full(100, 50.0)
    )
    restored = pickle.loads(pickle.dumps(likelihood))
    assert restored.full(unit) == pytest.approx(likelihood.full(unit), abs=1e-12)


def test_conditional_radius_moves_preserve_prior_and_likelihood_coordinates():
    from scipy.stats import ks_2samp

    from coupled_retrieval.baselines.review_rejuvenation import (
        conditional_interior_moves,
    )
    from coupled_retrieval.data.review_model import accepted_prior, decode

    original = accepted_prior(2000, 741)
    moved, report = conditional_interior_moves(original, steps=8, seed=742)
    assert report["maximum_radius_change_earth"] < 1e-9
    assert 0 < report["acceptance_fraction"] < 1
    unchanged = [0, 4, 5, 6, 7, 8, 10, 11, 12]
    np.testing.assert_array_equal(original[:, unchanged], moved[:, unchanged])
    np.testing.assert_allclose(
        decode(original)["radius"], decode(moved)["radius"], atol=1e-9
    )
    for j in (1, 2, 3, 9):
        assert ks_2samp(original[:, j], moved[:, j]).statistic < 0.06
