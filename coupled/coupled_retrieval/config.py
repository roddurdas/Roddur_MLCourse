"""Configuration loading and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when a configuration file is missing or internally inconsistent."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk.

    Args:
        path: YAML configuration path.

    Returns:
        Parsed configuration mapping.

    Raises:
        ConfigurationError: If the file is empty or its root is not a mapping.
    """

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ConfigurationError(
            f"Expected a YAML mapping in {config_path}, got {type(config).__name__}."
        )
    return config


def validate_poc_config(config: dict[str, Any]) -> None:
    """Validate cross-field constraints required by the proof of concept.

    Args:
        config: Parsed proof-of-concept configuration.

    Raises:
        ConfigurationError: If a required section or invariant is invalid.
    """

    required = {"project", "simulation", "split", "model", "training", "evaluation"}
    missing = sorted(required.difference(config))
    if missing:
        raise ConfigurationError(f"Missing configuration sections: {missing}")

    split = config["split"]
    total = sum(
        float(split[key])
        for key in ("train_fraction", "validation_fraction", "test_fraction")
    )
    if abs(total - 1.0) > 1e-10:
        raise ConfigurationError(f"Dataset split fractions sum to {total}, not 1.0.")

    simulation = config["simulation"]
    for lower_key, upper_key in (
        ("mass_min_earth", "mass_max_earth"),
        ("radius_min_earth", "radius_max_earth"),
        ("equilibrium_temperature_min_k", "equilibrium_temperature_max_k"),
        ("log_x_h2o_min", "log_x_h2o_max"),
    ):
        if float(simulation[lower_key]) >= float(simulation[upper_key]):
            raise ConfigurationError(
                f"Expected {lower_key} < {upper_key}; got "
                f"{simulation[lower_key]} and {simulation[upper_key]}."
            )
