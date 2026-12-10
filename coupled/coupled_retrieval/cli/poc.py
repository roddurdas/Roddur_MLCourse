"""Build, train, and evaluate the mandatory analytic proof-of-concept gate."""

from __future__ import annotations

import argparse
import logging
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from coupled_retrieval.config import load_config, validate_poc_config
from coupled_retrieval.data.build_dataset import build_dataset, save_dataset
from coupled_retrieval.data.preprocessing import DatasetPreprocessor
from coupled_retrieval.inference.plot_posteriors import plot_poc_diagnostics
from coupled_retrieval.models.mdn import MixtureDensityNetwork
from coupled_retrieval.reproducibility import (
    git_hash,
    seed_everything,
    write_json_atomic,
)
from coupled_retrieval.training.trainer import (
    TrainingSettings,
    save_training_checkpoint,
    train_mdn,
)
from coupled_retrieval.validation.evaluate_poc import (
    evaluate_gate,
    sample_mdn_posterior,
)

LOGGER = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config() -> Path:
    return _project_root() / "config" / "poc_config.yaml"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the analytic 2-D MDN proof-of-concept. Output is a statistical "
            "pipeline check and is not an astrophysical retrieval."
        )
    )
    parser.add_argument("--config", type=Path, default=_default_config())
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-simulations", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke-test with 1,000 simulations, 8 epochs, and 128 posterior draws.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Allow outputs in an existing run directory "
            "(individual files are replaced)."
        ),
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO"
    )
    return parser


def _package_versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "PyYAML")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _model_configuration(config: dict[str, Any]) -> dict[str, Any]:
    model = config["model"]
    return {
        "n_wavelengths": int(config["simulation"]["n_wavelengths"]),
        "n_components": int(model["n_components"]),
        "d_summary": int(model.get("d_summary", 128)),
        "hidden_dim": int(model["hidden_dim"]),
        "dropout": float(model["dropout"]),
        "min_scale": float(model["min_scale"]),
    }


def run(args: argparse.Namespace) -> int:
    """Execute a complete PoC run and return a shell-compatible status code."""

    config = load_config(args.config)
    if args.n_simulations is not None:
        config["simulation"]["n_simulations"] = args.n_simulations
    if args.max_epochs is not None:
        config["training"]["max_epochs"] = args.max_epochs
    if args.seed is not None:
        config["project"]["seed"] = args.seed
    if args.quick:
        config["simulation"]["n_simulations"] = 1000
        config["training"]["max_epochs"] = 8
        config["training"]["patience"] = 8
        config["evaluation"]["n_posterior_samples"] = 128
    validate_poc_config(config)

    seed = int(config["project"]["seed"])
    output = args.output or (_project_root() / str(config["project"]["output_dir"]))
    output = output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory {output} is not empty; pass --overwrite "
            "or choose another."
        )
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    LOGGER.info(
        "Building %d analytic simulations", config["simulation"]["n_simulations"]
    )
    dataset = build_dataset(config)
    dataset_artifacts = save_dataset(dataset, output / "dataset.npz")
    preprocessor = DatasetPreprocessor.fit(dataset)
    train_batch = preprocessor.transform_dataset(dataset, "train")
    validation_batch = preprocessor.transform_dataset(dataset, "validation")
    test_batch = preprocessor.transform_dataset(dataset, "test")

    model_config = _model_configuration(config)
    # Reset immediately before initialization so repeated CLI runs produce the
    # same initial weights as well as the same simulated data.
    seed_everything(seed)
    model = MixtureDensityNetwork(**model_config)
    settings = TrainingSettings.from_mapping(config["training"])
    result = train_mdn(
        model,
        train_batch,
        validation_batch,
        settings,
        seed=seed,
        device=args.device,
        checkpoint_directory=output / "checkpoints",
    )
    repository_hash = git_hash(_project_root())
    checkpoint = save_training_checkpoint(
        output / "best_model.pt",
        model,
        preprocessor,
        result,
        model_config=model_config,
        training_config=config["training"],
        dataset_sha256=dataset_artifacts.sha256,
        git_commit=repository_hash,
    )

    evaluation = config["evaluation"]
    posterior_samples, test_nll = sample_mdn_posterior(
        model,
        test_batch,
        preprocessor.target_transform,
        n_samples=int(evaluation["n_posterior_samples"]),
        device=result.device,
        batch_size=settings.batch_size,
    )
    test_indices = dataset.indices("test")
    train_indices = dataset.indices("train")
    gate = evaluate_gate(
        posterior_samples,
        dataset.targets[test_indices],
        dataset.targets[train_indices],
        test_nll_transformed=test_nll,
        coverage_levels=tuple(float(x) for x in evaluation["coverage_levels"]),
        coverage_tolerance=float(evaluation["coverage_tolerance"]),
        minimum_mae_improvement_fraction=float(
            evaluation["minimum_mae_improvement_fraction"]
        ),
        seed=seed,
    )
    np.savez_compressed(
        output / "test_posterior_samples.npz",
        simulation_id=dataset.simulation_id[test_indices],
        truth=dataset.targets[test_indices],
        posterior_samples=posterior_samples,
    )
    metrics = {
        "gate": gate.to_dict(),
        "seed": seed,
        "target_names": dataset.manifest["target_names"],
        "warning": (
            "Analytic statistical proof of concept only; not an astrophysical "
            "retrieval and not suitable for publication claims."
        ),
        "best_epoch": result.best_epoch,
        "best_validation_nll": result.best_validation_nll,
        "epochs_completed": len(result.history),
        "stopped_early": result.stopped_early,
        "device": result.device,
        "dataset_sha256": dataset_artifacts.sha256,
        "checkpoint": str(checkpoint),
        "git_commit": repository_hash,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": _package_versions(),
            "torch_cuda_available": torch.cuda.is_available(),
        },
    }
    write_json_atomic(metrics, output / "gate_metrics.json")
    plot_poc_diagnostics(
        result=result,
        posterior_samples=posterior_samples,
        truth=dataset.targets[test_indices],
        gate=gate,
        output_path=output / "poc_diagnostics.png",
    )
    LOGGER.info(
        "PoC gate %s; metrics=%s",
        "PASSED" if gate.passed else "DID NOT PASS",
        output / "gate_metrics.json",
    )
    # A scientifically meaningful gate failure is a completed experiment, not a
    # process crash. CI/automation reads gate.passed from JSON.
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""

    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(args)
    except Exception:
        LOGGER.exception("Proof-of-concept run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
