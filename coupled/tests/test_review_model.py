import numpy as np
import pytest

from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.review_model import (
    accepted_prior,
    analytic_depth,
    decode,
    log_likelihood,
)


def test_bin_integral_of_linear_spectrum_and_reject_extrapolation():
    wave = np.array([0.5, 0.7, 1.1, 1.5, 2.0])
    lo, hi = np.array([0.6, 0.9]), np.array([1.3, 1.9])
    response = bin_response_matrix(wave, lo, hi)
    np.testing.assert_allclose(response @ np.ones(5), 1, atol=1e-14)
    np.testing.assert_allclose(
        response @ (3 * wave + 7), 3 * (lo + hi) / 2 + 7, atol=1e-14
    )
    with pytest.raises(ValueError):
        bin_response_matrix(wave, [0.4], [0.8])


def test_iid_prior_closes_and_respects_selected_support():
    unit = accepted_prior(1000, 191)
    p = decode(unit)
    np.testing.assert_allclose(p["interior"].sum(1), 1)
    np.testing.assert_allclose(p["vmr"].sum(1), 1)
    assert np.all((p["radius"] >= 1) & (p["radius"] <= 3.5))
    np.testing.assert_array_equal(unit, accepted_prior(1000, 191))


def test_support_check_integrates_over_allowed_mass_instead_of_using_test_truth():
    from coupled_retrieval.data.review_model import feasible_radius_support

    unit = accepted_prior(100, 994)
    p = decode(unit)
    physical = np.column_stack(
        (
            p["interior"],
            p["atmosphere"],
            p["teq"],
            p["age"],
            p["kappa"],
            p["gamma"],
            p["cloud"],
        )
    )
    assert feasible_radius_support(physical).all()
    physical[:, :4] = np.array([0.3, 0.3, 0.2, 0.2])
    physical[:, 9] = 1200
    physical[:, 10] = 1
    assert not feasible_radius_support(physical).any()


def test_reference_uses_candidate_dependent_scalar_noise_and_same_forward():
    u = accepted_prior(1, 922)[0]
    wave = np.geomspace(0.6, 5.3, 100)
    depth = analytic_depth(u, wave)[0]
    p = decode(u)
    x = np.r_[p["mass"][0], p["radius"][0], depth]
    sig = np.full(100, 50.0)
    actual = log_likelihood(u, x, wave, np.eye(100), sig)
    scales = np.r_[0.05 * p["mass"], 0.02 * p["radius"], sig]
    expected = -np.sum(np.log(scales)) - len(scales) / 2 * np.log(2 * np.pi)
    assert actual == pytest.approx(expected)


def test_review_forward_reproduces_existing_analytic_simulator():
    import pandas as pd

    from coupled_retrieval.data.generate_interior_grid import compute_mass_radius
    from coupled_retrieval.data.generate_spectra import generate_analytic_spectra

    u = accepted_prior(12, 612)
    p = decode(u)
    frame = pd.DataFrame(
        dict(
            simulation_id=np.arange(len(u)),
            M_p_true=p["mass"],
            f_iron=p["interior"][:, 0],
            f_rock=p["interior"][:, 1],
            f_water=p["interior"][:, 2],
            f_HHe=p["interior"][:, 3],
            T_eq=p["teq"],
            incident_flux_earth=(p["teq"] / 278.5) ** 4,
            age_gyr=p["age"],
        )
    )
    frame = compute_mass_radius(frame)
    np.testing.assert_allclose(frame.R_p_true, p["radius"], rtol=1e-14)
    atm = pd.DataFrame(
        dict(
            simulation_id=np.arange(len(u)),
            X_H2O=p["vmr"][:, 2],
            X_CO2=p["vmr"][:, 3],
            X_CH4=p["vmr"][:, 4],
            X_H2=p["vmr"][:, 0],
            mu_g_mol=p["mu"],
            log_P_cloud=np.log10(p["cloud"]),
        )
    )
    wave = np.geomspace(0.6, 5.3, 100)
    old = generate_analytic_spectra(frame, atm, wave)
    np.testing.assert_allclose(
        analytic_depth(u, wave), old.noiseless_depth_ppm, rtol=1e-13, atol=1e-10
    )


@pytest.mark.parametrize("kind", ["mdn", "flow"])
def test_twelve_parameter_estimators_have_finite_gradients_and_joint_draws(kind):
    import importlib.util
    from pathlib import Path

    import torch

    path = Path(__file__).resolve().parents[1] / "scripts/run_review_study.py"
    spec = importlib.util.spec_from_file_location("review_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(1)
    model = module.Posterior(12, kind)
    scalar = torch.randn(4, 4)
    spectrum = torch.randn(4, 4, 100)
    distribution = model.distribution(scalar, spectrum)
    loss = -distribution.log_prob(torch.randn(4, 12)).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert distribution.sample((8,)).shape == (8, 4, 12)


def test_bulk_encoder_constant_branch_optimization_preserves_output(monkeypatch):
    import importlib
    from pathlib import Path

    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("run_review_study")
    encoder = module.ReviewEncoder().eval()
    scalar = torch.randn(6, 4)
    spectrum = torch.zeros(6, 4, 100)
    mapping = encoder.spectral(spectrum)
    expected = encoder.fusion(
        torch.cat((encoder.scalar(scalar), mapping.mean(-1), mapping.amax(-1)), dim=-1)
    )
    torch.testing.assert_close(
        encoder(scalar, spectrum), expected, rtol=1e-5, atol=1e-6
    )
