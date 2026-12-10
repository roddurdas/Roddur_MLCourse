"""Declare a compact atmospheric prior before final posterior testing."""

# ruff: noqa: E402, E501
from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

import numpy as np
import rescue_experiments as study
from petitRADTRANS.radtrans import Radtrans

from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT, OLD = study.ROOT, study.OLD


def compact_mask(depth, hydrostatic_invalid, cold_cia, maximum_radius, radius10):
    """Fixed physical-domain conditions, with no noise or posterior outcomes."""
    return (
        (~np.asarray(hydrostatic_invalid))
        & (~np.asarray(cold_cia))
        & np.isfinite(maximum_radius)
        & (maximum_radius / radius10 <= 2.0)
        & np.isfinite(depth).all(1)
        & (depth > 0).all(1)
        & (depth < 1e6).all(1)
    )


def prepare():
    if (ROOT / "evidence/frozen_before_final_tests.json").exists():
        raise RuntimeError("This amendment must precede final evaluation")
    invalidated = ROOT / "evidence/invalidated_unrestricted_band_runs"
    invalidated.mkdir(exist_ok=True)
    for name in ("full_band_cnn_bulk_seed42", "full_band_cnn_bulk_seed43"):
        origin = ROOT / "runs" / name
        if origin.exists():
            shutil.move(str(origin), str(invalidated / name))
        log = ROOT / "logs" / f"{name}_training.log"
        if log.exists():
            shutil.move(str(log), str(invalidated / f"{name}_training.log"))
    for filename in ("queue_gpu.log", "finalizer.log"):
        path = ROOT / "logs" / filename
        if path.exists():
            shutil.move(str(path), str(invalidated / filename))
    state = ROOT / "evidence/queue_status.json"
    if state.exists():
        shutil.copy2(state, invalidated / "queue_before_domain_amendment.json")
    reports = []
    for name, source, spectra_source in (
        ("original", OLD / "data/design.npz", OLD / "data/prt_spectra.npz"),
        ("fresh", ROOT / "data/full_fresh.npz", None),
    ):
        data = np.load(source)
        unit = data["unit"]
        depth = (
            np.load(spectra_source)["noiseless"] if spectra_source else data["depth"]
        )
        physical = study.decode(unit)
        flag_path = (
            ROOT
            / "data"
            / (
                "original_full_domain_flags.npz"
                if name == "original"
                else "fresh_full_domain_flags.npz"
            )
        )
        if not flag_path.exists():
            bad, cold, largest = [], [], []
            for row in range(len(unit)):
                tp = study.compute_tp_profile(
                    physical["teq"][row],
                    physical["kappa"][row],
                    physical["gamma"][row],
                    study.PRESSURE,
                    physical["gravity"][row],
                )
                radii = Radtrans._compute_radius_hydrostatic_equilibrium(
                    study.PRESSURE,
                    tp,
                    np.full(100, physical["mu"][row]),
                    physical["gravity"][row],
                    10.0,
                    physical["radius"][row] * study.R_EARTH,
                    True,
                )
                bad.append(bool(np.any(~np.isfinite(radii)) or np.any(radii <= 0)))
                cold.append(bool(tp.min() < 200))
                largest.append(float(np.max(radii) / study.R_EARTH))
            np.savez_compressed(
                flag_path,
                hydrostatic_invalid=bad,
                cold_cia=cold,
                maximum_atmospheric_radius_earth=largest,
            )
        flags = np.load(flag_path)
        mask = compact_mask(
            depth,
            flags["hydrostatic_invalid"],
            flags["cold_cia"],
            flags["maximum_atmospheric_radius_earth"],
            physical["radius"],
        )
        path = ROOT / "data" / f"compact_{name}.npz"
        np.savez_compressed(
            path,
            accepted=mask,
            radius_extent_ratio=flags["maximum_atmospheric_radius_earth"]
            / physical["radius"],
        )
        reports.append(
            dict(
                population=name,
                rows=len(mask),
                retained=int(mask.sum()),
                by_split={
                    str(i): dict(
                        original=int((data["split"] == i).sum()),
                        retained=int((mask & (data["split"] == i)).sum()),
                    )
                    for i in np.unique(data["split"])
                },
                mask_sha256=sha256_file(path),
            )
        )
        if name == "original":
            training = data["split"] == 0
            d = depth[training]
            retained = mask[training]
            observed_training = d + data["spectral_noise"][training]
            audit = dict(
                training_only=True,
                training_rows=len(d),
                mean_depth_over_one_million_ppm=int((d.mean(1) > 1e6).sum()),
                all_bin_depth_over_one_million_rows=int((d >= 1e6).any(1).sum()),
                mean_depth_quantiles_ppm=np.quantile(
                    d.mean(1), [0, 0.5, 0.9, 0.99, 0.999, 1]
                ).tolist(),
                original_depth_scale_min_median_max_ppm=np.quantile(
                    observed_training.std(0), [0, 0.5, 1]
                ).tolist(),
                compact_depth_scale_min_median_max_ppm=np.quantile(
                    observed_training[retained].std(0), [0, 0.5, 1]
                ).tolist(),
                interpretation="Impossible and near-divergent old-prior atmospheres dominate ordinary standardization. This demonstrates a severe scaling problem but does not isolate the sole cause of earlier neural failures.",
            )
            write_json_atomic(audit, ROOT / "evidence/training_scaling_audit.json")
    write_json_atomic(
        dict(
            declared_at_utc=datetime.now(UTC).isoformat(),
            criterion="Finite positive raw hydrostatic radii; maximum pressure-grid radius <= 2*R10; no layer below 200 K; all noiseless transit depths strictly between 0 and 1e6 ppm",
            interpretation="A narrower compact static-atmosphere prior, not proof of full physical validity. Apply the same physical restriction to train, validation and fresh final populations. Retain original unfiltered results and masks. No posterior score was inspected before declaring this correction.",
            populations=reports,
            encoder="flat",
            encoder_rule="Declared complete-vector encoder for the corrected cohort, not selected by final outcomes",
            original_full_r10_changed=False,
            stopped_unrestricted_band_runs=[
                "full_band_cnn_bulk_seed42",
                "full_band_cnn_bulk_seed43",
            ],
        ),
        ROOT / "evidence/compact_domain_amendment.json",
    )
    write_json_atomic(
        dict(
            problem="full_band",
            selected_encoder="flat",
            rule="Declared full-vector encoder for the compact-prior experiment before final tests; not the old-prior validation winner",
            candidates=[],
        ),
        ROOT / "evidence/selection_full_band.json",
    )
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    prepare()
