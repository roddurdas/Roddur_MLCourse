#!/usr/bin/env python3
"""Aggregate independent PoC runs without selecting a favorable seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from coupled_retrieval.reproducibility import write_json_atomic
from coupled_retrieval.validation.coverage_tests import (
    expected_coverage_probability,
    simulation_based_calibration,
)


def _load_run(directory: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    metrics_path = directory / "gate_metrics.json"
    manifest_path = directory / "dataset.manifest.json"
    samples_path = directory / "test_posterior_samples.npz"
    for path in (metrics_path, manifest_path, samples_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required PoC artifact does not exist: {path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metrics.get("dataset_sha256") != manifest.get("archive_sha256"):
        raise ValueError(f"Dataset hash disagreement in {directory}.")
    with np.load(samples_path, allow_pickle=False) as archive:
        truth = np.asarray(archive["truth"], dtype=np.float64)
        samples = np.asarray(archive["posterior_samples"], dtype=np.float64)
    if samples.ndim != 3 or truth.shape != (samples.shape[0], samples.shape[2]):
        raise ValueError(f"Invalid posterior/truth shapes in {samples_path}.")
    if np.any(~np.isfinite(samples)) or np.any(~np.isfinite(truth)):
        raise ValueError(f"Non-finite posterior artifact in {samples_path}.")
    metadata = {
        "directory": str(directory.resolve()),
        "seed": int(manifest["seeds"]["master"]),
        "dataset_sha256": metrics["dataset_sha256"],
        "git_commit": metrics.get("git_commit", "unknown"),
        "passed": bool(metrics["gate"]["passed"]),
        "maximum_coverage_error": float(metrics["gate"]["maximum_coverage_error"]),
        "mae_improvement_fraction": metrics["gate"]["mae_improvement_fraction"],
        "contraction": metrics["gate"]["contraction"],
        "sbc_ecdf_deviation": metrics["gate"]["sbc_ecdf_deviation"],
        "sbc_dkw_95_bound": float(metrics["gate"]["sbc_dkw_95_bound"]),
        "n_test_cases": int(truth.shape[0]),
        "n_posterior_draws": int(samples.shape[1]),
    }
    return metadata, samples, truth


def summarize_runs(
    run_directories: list[Path], *, randomization_seed: int = 420044
) -> dict[str, Any]:
    """Summarize per-run gates and calibration over their pooled test cases.

    Args:
        run_directories: Independent PoC artifact directories.
        randomization_seed: Seed used only for randomized SBC tie handling.

    Returns:
        JSON-compatible multi-seed summary.

    Raises:
        ValueError: If no runs are given or artifact contracts disagree.
        FileNotFoundError: If a required artifact is missing.
    """

    if not run_directories:
        raise ValueError("At least one PoC run directory is required.")
    loaded = [_load_run(Path(directory)) for directory in run_directories]
    metadata = [item[0] for item in loaded]
    draw_counts = {item[1].shape[1] for item in loaded}
    target_counts = {item[1].shape[2] for item in loaded}
    if len(draw_counts) != 1 or len(target_counts) != 1:
        raise ValueError("Runs must use the same posterior draw and target counts.")

    samples = np.concatenate([item[1] for item in loaded], axis=0)
    truth = np.concatenate([item[2] for item in loaded], axis=0)
    levels = (0.50, 0.68, 0.90, 0.95)
    coverage = expected_coverage_probability(samples, truth, levels)
    sbc = simulation_based_calibration(samples, truth, seed=randomization_seed)
    coverage_error = max(
        float(np.max(np.abs(actual - level))) for level, actual in coverage.items()
    )
    sbc_within = sbc.ecdf_maximum_deviation <= sbc.dkw_95_bound
    return {
        "n_runs": len(loaded),
        "seeds": [item["seed"] for item in metadata],
        "all_declared_gates_passed": all(item["passed"] for item in metadata),
        "n_test_cases_pooled": int(truth.shape[0]),
        "n_posterior_draws_per_case": int(samples.shape[1]),
        "per_run": metadata,
        "pooled": {
            "coverage": {
                f"{level:.2f}": [float(value) for value in actual]
                for level, actual in coverage.items()
            },
            "maximum_coverage_error": coverage_error,
            "sbc_ecdf_deviation": [
                float(value) for value in sbc.ecdf_maximum_deviation
            ],
            "sbc_dkw_95_bound": float(sbc.dkw_95_bound),
            "sbc_within_marginal_dkw_95": [bool(value) for value in sbc_within],
            "sbc_ks_pvalues_diagnostic_only": [
                float(value) for value in sbc.ks_pvalues
            ],
        },
        "interpretation": (
            "Pooling dependent model fits is a robustness summary, not a single "
            "SBC experiment and not evidence of astrophysical validity. A KS "
            "p-value is diagnostic only; exact-likelihood and joint calibration "
            "comparisons remain required."
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pool independent analytic PoC calibration artifacts."
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--randomization-seed", type=int, default=420044)
    return parser


def main() -> int:
    """Run the multi-seed summary CLI."""

    args = _parser().parse_args()
    summary = summarize_runs(args.runs, randomization_seed=args.randomization_seed)
    if args.output is not None:
        write_json_atomic(summary, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
