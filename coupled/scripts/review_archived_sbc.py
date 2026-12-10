"""Fresh independent-prior SBC follow-up for the three archived PoC fits."""

# ruff: noqa: E402

from __future__ import annotations

import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from run_review_study import ROOT, diagnostics
from scipy.special import expit

from coupled_retrieval.data.generate_interior_grid import compute_mass_radius
from coupled_retrieval.data.generate_spectra import generate_analytic_spectra
from coupled_retrieval.training.trainer import load_training_checkpoint


def main():
    from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

    torch.set_num_threads(1)
    rng = np.random.default_rng(20261028)
    rows = []
    while sum(len(x[0]) for x in rows) < 5000:
        unit = rng.uniform(1e-7, 1 - 1e-7, (10000, 12))
        hhe = 10 ** (-4 + unit[:, 3] * np.log10(2000))
        iron = 1 - np.sqrt(1 - unit[:, 1])
        rock = (1 - iron) * unit[:, 2]
        frame = pd.DataFrame(
            dict(
                simulation_id=np.arange(len(unit)),
                M_p_true=1 + 7 * unit[:, 0],
                f_iron=(1 - hhe) * iron,
                f_rock=(1 - hhe) * rock,
                f_water=(1 - hhe) * (1 - iron - rock),
                f_HHe=hhe,
                T_eq=200 + 1000 * unit[:, 8],
                age_gyr=1 + 9 * unit[:, 9],
                incident_flux_earth=((200 + 1000 * unit[:, 8]) / 278.5) ** 4,
            )
        )
        frame = compute_mass_radius(frame)
        good = (frame.R_p_true >= 1) & (frame.R_p_true <= 3.5)
        rows.append((unit[good], frame.loc[good].copy()))
        if sum(len(x[0]) for x in rows) >= 5000:
            break
    unit = np.concatenate([x[0] for x in rows])[:5000]
    interior = pd.concat([x[1] for x in rows], ignore_index=True).iloc[:5000].copy()
    interior["simulation_id"] = np.arange(5000)
    trace = 10 ** np.column_stack(
        (-6 + 5 * unit[:, 4], -8 + 6 * unit[:, 5], -8 + 6 * unit[:, 6])
    )
    primordial = unit[:, 10] < expit(
        (np.log10(interior.f_HHe.to_numpy()) - np.log10(0.002)) / 0.45
    )
    share = np.where(
        primordial, 0.70 + 0.29 * unit[:, 11], 10 ** (-4 + 3 * unit[:, 11])
    )
    hhe = (1 - trace.sum(1)) * share
    n2 = (1 - trace.sum(1)) * (1 - share)
    mu = np.column_stack((trace, n2, 0.85 * hhe, 0.15 * hhe)) @ np.array(
        [18.01528, 44.0095, 16.0425, 28.0134, 2.01588, 4.002602]
    )
    atmosphere = pd.DataFrame(
        dict(
            simulation_id=np.arange(5000),
            X_H2O=trace[:, 0],
            X_CO2=trace[:, 1],
            X_CH4=trace[:, 2],
            X_H2=0.85 * hhe,
            mu_g_mol=mu,
            log_P_cloud=-5 + 6 * unit[:, 7],
        )
    )
    wave = np.geomspace(0.6, 5.3, 100)
    spectrum = generate_analytic_spectra(interior, atmosphere, wave, seed=20261029)
    scalar = np.column_stack(
        (
            interior.M_p_true.to_numpy() * (1 + 0.05 * rng.normal(size=5000)),
            interior.R_p_true.to_numpy() * (1 + 0.02 * rng.normal(size=5000)),
            np.full(5000, np.log(0.05)),
            np.full(5000, np.log(0.02)),
        )
    )
    truth = np.column_stack((interior.f_water, -6 + 5 * unit[:, 4]))
    directory = ROOT / "runs/archived_iid_sbc"
    directory.mkdir(exist_ok=True)
    np.savez_compressed(
        directory / "fresh_iid_dataset.npz",
        scalar=scalar,
        truth=truth,
        depth=spectrum.observed_depth_ppm,
        sigma=spectrum.uncertainty_ppm,
        wavelength=wave,
    )
    for seed in (42, 43, 44):
        checkpoint_path = (
            Path(__file__).resolve().parents[1]
            / f"artifacts/poc_noleak_seed{seed}/best_model.pt"
        )
        if not checkpoint_path.exists():
            checkpoint_path = ROOT / "evidence/archived_checkpoints" / f"seed{seed}.pt"
        model, preprocessor, _ = load_training_checkpoint(checkpoint_path)
        scalar_features, spectral_channels, _, _ = preprocessor.transform_observations(
            scalar,
            spectrum.observed_depth_ppm,
            spectrum.uncertainty_ppm,
            np.ones((5000, 100), dtype=bool),
            wave,
        )
        torch.manual_seed(seed + 9876)
        output = []
        for start in range(0, 5000, 100):
            draws = model.sample(
                torch.tensor(scalar_features[start : start + 100], dtype=torch.float32),
                torch.tensor(
                    spectral_channels[start : start + 100], dtype=torch.float32
                ),
                512,
            )
            output.append(preprocessor.target_transform.inverse(draws.numpy()))
        samples = np.concatenate(output)
        # Fixed physical rescaling defines a metric independent of test data.
        scaled_samples = samples.copy()
        scaled_samples[..., 1] = (samples[..., 1] + 6) / 5
        scaled_truth = truth.copy()
        scaled_truth[:, 1] = (truth[:, 1] + 6) / 5
        metrics, ranks = diagnostics(scaled_samples, scaled_truth, seed)
        metrics.update(
            seed=seed,
            checkpoint_sha256=sha256_file(checkpoint_path),
            scope=(
                "Fresh IID theoretical PoC prior; "
                "5000 independent cases shared across fits"
            ),
            correction=(
                "Archived LHS pool is descriptive; this follow-up uses IID cases"
            ),
        )
        write_json_atomic(metrics, directory / f"seed{seed}_metrics.json")
        np.savez_compressed(
            directory / f"seed{seed}_samples.npz",
            samples=samples,
            truth=truth,
            ranks=ranks,
        )
        print(seed, metrics, flush=True)


if __name__ == "__main__":
    main()
