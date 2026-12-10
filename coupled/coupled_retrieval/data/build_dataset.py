"""Deterministic proof-of-concept dataset assembly and serialization.

The archive produced here intentionally separates observations, target
parameters, and nuisance truth.  This prevents accidental target leakage while
retaining enough simulator state for posterior-predictive and provenance audits.
All arrays have numeric or boolean dtypes so archives can always be opened with
``allow_pickle=False``.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from coupled_retrieval.config import load_config, validate_poc_config
from coupled_retrieval.data.generate_interior_grid import (
    add_observational_noise,
    compute_mass_radius,
    sample_interior_params,
)
from coupled_retrieval.data.generate_spectra import (
    NoiseModel,
    generate_analytic_spectra,
    sample_atmosphere_params,
    wavelength_grid,
)
from coupled_retrieval.reproducibility import git_hash, sha256_file, write_json_atomic

SCHEMA_VERSION = "1.1"
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
TARGET_NAMES = ("f_water", "log_X_H2O")
SCALAR_OBSERVATION_NAMES = (
    "M_obs",
    "R_obs",
    "ln_fractional_sigma_M",
    "ln_fractional_sigma_R",
)
SCALAR_TRUTH_NAMES = ("M_true", "R_true")

NUISANCE_NAMES = (
    "f_iron",
    "f_rock",
    "f_HHe",
    "T_eq",
    "incident_flux_earth",
    "age_gyr",
    "R_core_true",
    "R_env_true",
    "log_X_CO2",
    "log_X_CH4",
    "log_P_cloud",
    "X_H2O",
    "X_CO2",
    "X_CH4",
    "X_N2",
    "X_H2",
    "X_He",
    "X_H2He",
    "mu_g_mol",
    "p_primordial_prior",
)

_ARRAY_NAMES = (
    "simulation_id",
    "split",
    "scalar_observations",
    "scalar_truth",
    "scalar_uncertainties",
    "targets",
    "nuisance",
    "atmosphere_class",
    "wavelengths_um",
    "spectrum_depth_ppm",
    "spectrum_noiseless_depth_ppm",
    "spectrum_uncertainty_ppm",
    "spectrum_mask",
)


@dataclass(frozen=True)
class DatasetBundle:
    """In-memory representation of the fixed-grid PoC simulation dataset.

    Attributes:
        simulation_id: Immutable candidate IDs retained through rejection.
        split: Integer split codes defined by :data:`SPLIT_CODES`.
        scalar_observations: Observed mass/radius and the declared log
            fractional precisions. The latter are constants in the fixed-error
            PoC and cannot reveal the noise-free mass or radius.
        scalar_truth: Noise-free mass and radius.
        scalar_uncertainties: Positive mass and radius standard deviations.
        targets: ``f_water, log_X_H2O`` in physical coordinates.
        nuisance: Numeric latent and derived truth, named in the manifest.
        atmosphere_class: Zero for secondary N2 and one for primordial H2/He.
        wavelengths_um: Shared, strictly increasing wavelength grid.
        spectrum_depth_ppm: Observed transit depths.
        spectrum_noiseless_depth_ppm: Noise-free transit depths.
        spectrum_uncertainty_ppm: Per-bin one-sigma errors.
        spectrum_mask: True where a spectral bin is observed and valid.
        manifest: JSON-compatible schema, simulator, and provenance metadata.
    """

    simulation_id: np.ndarray
    split: np.ndarray
    scalar_observations: np.ndarray
    scalar_truth: np.ndarray
    scalar_uncertainties: np.ndarray
    targets: np.ndarray
    nuisance: np.ndarray
    atmosphere_class: np.ndarray
    wavelengths_um: np.ndarray
    spectrum_depth_ppm: np.ndarray
    spectrum_noiseless_depth_ppm: np.ndarray
    spectrum_uncertainty_ppm: np.ndarray
    spectrum_mask: np.ndarray
    manifest: dict[str, Any]

    def arrays(self) -> dict[str, np.ndarray]:
        """Return all serializable arrays under stable schema keys."""

        return {name: np.asarray(getattr(self, name)) for name in _ARRAY_NAMES}

    def indices(self, split: str) -> np.ndarray:
        """Return row indices belonging to a named split.

        Args:
            split: ``train``, ``validation``, or ``test``.

        Returns:
            One-dimensional integer indices.
        """

        if split not in SPLIT_CODES:
            raise ValueError(
                f"Unknown split {split!r}; expected one of {tuple(SPLIT_CODES)}."
            )
        return np.flatnonzero(self.split == SPLIT_CODES[split])

    def validate(self) -> None:
        """Validate shapes, support, masks, and split/ID invariants."""

        ids = np.asarray(self.simulation_id)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("simulation_id must be a non-empty one-dimensional array.")
        if ids.dtype.kind not in "iu" or np.unique(ids).size != ids.size:
            raise ValueError("simulation_id values must be unique integers.")
        n_rows = ids.size
        wavelengths = np.asarray(self.wavelengths_um)
        if (
            wavelengths.ndim != 1
            or wavelengths.size < 2
            or np.any(~np.isfinite(wavelengths))
            or np.any(wavelengths <= 0)
            or np.any(np.diff(wavelengths) <= 0)
        ):
            raise ValueError("wavelengths_um must be finite, positive, and increasing.")
        n_wavelengths = wavelengths.size

        expected_shapes = {
            "split": (n_rows,),
            "scalar_observations": (n_rows, len(SCALAR_OBSERVATION_NAMES)),
            "scalar_truth": (n_rows, len(SCALAR_TRUTH_NAMES)),
            "scalar_uncertainties": (n_rows, 2),
            "targets": (n_rows, len(TARGET_NAMES)),
            "nuisance": (n_rows, len(NUISANCE_NAMES)),
            "atmosphere_class": (n_rows,),
            "spectrum_depth_ppm": (n_rows, n_wavelengths),
            "spectrum_noiseless_depth_ppm": (n_rows, n_wavelengths),
            "spectrum_uncertainty_ppm": (n_rows, n_wavelengths),
            "spectrum_mask": (n_rows, n_wavelengths),
        }
        for name, shape in expected_shapes.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(
                    f"{name} has shape {np.asarray(getattr(self, name)).shape}; "
                    f"expected {shape}."
                )
        for name, array in self.arrays().items():
            if array.dtype.kind == "O":
                raise ValueError(f"{name} has forbidden object dtype.")

        split_codes = np.asarray(self.split)
        if split_codes.dtype.kind not in "iu" or not set(
            np.unique(split_codes).tolist()
        ).issubset(set(SPLIT_CODES.values())):
            raise ValueError("split contains unknown or non-integer codes.")
        if n_rows >= len(SPLIT_CODES) and any(
            not np.any(split_codes == code) for code in SPLIT_CODES.values()
        ):
            raise ValueError("Every named split must contain at least one row.")

        for name in (
            "scalar_observations",
            "scalar_truth",
            "scalar_uncertainties",
            "targets",
            "nuisance",
            "spectrum_noiseless_depth_ppm",
        ):
            if np.any(~np.isfinite(np.asarray(getattr(self, name), dtype=float))):
                raise ValueError(f"{name} must contain only finite values.")
        if np.any(np.asarray(self.scalar_uncertainties) <= 0):
            raise ValueError("scalar_uncertainties must be strictly positive.")

        mask = np.asarray(self.spectrum_mask)
        if mask.dtype.kind != "b":
            raise ValueError("spectrum_mask must have boolean dtype.")
        depth = np.asarray(self.spectrum_depth_ppm, dtype=float)
        sigma = np.asarray(self.spectrum_uncertainty_ppm, dtype=float)
        if np.any(mask & ~np.isfinite(depth)):
            raise ValueError("Observed spectral bins must have finite depths.")
        if np.any(mask & (~np.isfinite(sigma) | (sigma <= 0))):
            raise ValueError("Observed spectral bins must have finite positive errors.")

        if np.any((self.targets[:, 0] <= 0) | (self.targets[:, 0] >= 1)):
            raise ValueError("f_water targets must lie strictly between zero and one.")
        target_bounds = self.manifest.get("target_bounds", {})
        if "log_X_H2O" in target_bounds:
            lower, upper = target_bounds["log_X_H2O"]
            if np.any((self.targets[:, 1] <= lower) | (self.targets[:, 1] >= upper)):
                raise ValueError(
                    "log_X_H2O targets lie outside configured open bounds."
                )


@dataclass(frozen=True)
class DatasetArtifacts:
    """Paths and checksum emitted by :func:`save_dataset`."""

    archive: Path
    manifest: Path
    checksum: Path
    sha256: str


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "poc_config.yaml"


def _seed(base_seed: int, stream: int, batch: int = 0) -> int:
    """Derive independent deterministic uint32 streams from a master seed."""

    state = np.random.SeedSequence([int(base_seed), int(stream), int(batch)])
    return int(state.generate_state(1, dtype=np.uint32)[0])


def _json_ready(value: Any) -> Any:
    """Convert nested NumPy/config values into deterministic JSON values."""

    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _accepted_interior_models(
    n_simulations: int,
    simulation_config: Mapping[str, Any],
    seed: int,
    max_candidate_multiplier: int,
) -> tuple[Any, int]:
    """Sample and replenish candidates until exactly ``n_simulations`` survive."""

    radius_min = float(simulation_config["radius_min_earth"])
    radius_max = float(simulation_config["radius_max_earth"])
    if not 0 < radius_min < radius_max:
        raise ValueError(
            "Expected 0 < radius_min_earth < radius_max_earth, got "
            f"{radius_min} and {radius_max}."
        )
    if max_candidate_multiplier < 1:
        raise ValueError("max_candidate_multiplier must be at least one.")

    accepted = []
    n_accepted = 0
    candidate_id = 0
    batch = 0
    candidate_limit = max_candidate_multiplier * n_simulations
    while n_accepted < n_simulations:
        remaining = n_simulations - n_accepted
        draw = max(256, int(np.ceil(1.5 * remaining)))
        draw = min(draw, candidate_limit - candidate_id)
        if draw <= 0:
            raise RuntimeError(
                "Radius rejection exhausted the candidate budget: accepted "
                f"{n_accepted}/{n_simulations} within [{radius_min}, {radius_max}] "
                f"after {candidate_id} candidates."
            )
        frame = sample_interior_params(
            draw,
            seed=_seed(seed, 10, batch),
            config=simulation_config,
        )
        frame["simulation_id"] = np.arange(
            candidate_id, candidate_id + draw, dtype=np.int64
        )
        frame = compute_mass_radius(frame)
        radius = frame["R_p_true"].to_numpy(dtype=float)
        valid_positions = np.flatnonzero(
            (radius >= radius_min) & (radius <= radius_max)
        )

        if valid_positions.size >= remaining:
            final_position = int(valid_positions[remaining - 1])
            considered = frame.iloc[: final_position + 1]
            valid = considered[
                (considered["R_p_true"] >= radius_min)
                & (considered["R_p_true"] <= radius_max)
            ]
        else:
            final_position = draw - 1
            valid = frame.iloc[valid_positions]
        accepted.append(valid.copy())
        n_accepted += len(valid)
        candidate_id += final_position + 1
        batch += 1

    import pandas as pd

    result = pd.concat(accepted, ignore_index=True)
    if len(result) != n_simulations:
        raise RuntimeError(
            f"Internal replenishment error: assembled {len(result)} rows, "
            f"expected {n_simulations}."
        )
    return result, candidate_id


def assign_split_codes(
    simulation_id: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> np.ndarray:
    """Assign exact, disjoint splits without changing immutable IDs.

    Fractions are converted to counts with the largest-remainder method, so the
    output always contains exactly the input number of rows.
    """

    ids = np.asarray(simulation_id)
    if ids.ndim != 1 or np.unique(ids).size != ids.size:
        raise ValueError("simulation_id must be a one-dimensional unique array.")
    fractions = np.asarray(
        [train_fraction, validation_fraction, test_fraction], dtype=float
    )
    if np.any(~np.isfinite(fractions)) or np.any(fractions < 0):
        raise ValueError("Split fractions must be finite and non-negative.")
    if not np.isclose(fractions.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError(f"Split fractions sum to {fractions.sum()}, not one.")
    raw_counts = ids.size * fractions
    counts = np.floor(raw_counts).astype(int)
    remainder = ids.size - int(counts.sum())
    order = np.argsort(-(raw_counts - counts), kind="stable")
    counts[order[:remainder]] += 1

    permutation = np.random.default_rng(seed).permutation(ids.size)
    codes = np.empty(ids.size, dtype=np.uint8)
    start = 0
    for code, count in enumerate(counts):
        stop = start + int(count)
        codes[permutation[start:stop]] = code
        start = stop
    return codes


def _id_digest(ids: np.ndarray) -> str:
    import hashlib

    canonical = np.sort(np.asarray(ids, dtype="<i8"))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def build_dataset(
    config: Mapping[str, Any] | None = None,
    *,
    n_simulations: int | None = None,
    seed: int | None = None,
    max_candidate_multiplier: int = 100,
) -> DatasetBundle:
    """Build the deterministic analytic PoC dataset.

    Radius support is enforced on noise-free radii. Rejected candidates are not
    renumbered; fresh deterministic candidate batches replenish them until the
    requested accepted count is reached.

    Args:
        config: Validated PoC configuration, or ``None`` for the repository
            default.
        n_simulations: Optional count override; defaults to 10,000 in config.
        seed: Optional master-seed override.
        max_candidate_multiplier: Safety cap for radius-rejection candidates.

    Returns:
        Validated dataset bundle with exactly the requested number of rows.
    """

    if config is None:
        mutable_config = load_config(_default_config_path())
    else:
        mutable_config = copy.deepcopy(dict(config))
    if n_simulations is not None:
        mutable_config["simulation"]["n_simulations"] = int(n_simulations)
    if seed is not None:
        mutable_config["project"]["seed"] = int(seed)
    validate_poc_config(mutable_config)

    project = mutable_config["project"]
    simulation = mutable_config["simulation"]
    split_config = mutable_config["split"]
    count = int(simulation["n_simulations"])
    master_seed = int(project["seed"])
    if count < 3:
        raise ValueError(f"n_simulations must be at least three, got {count}.")
    if master_seed < 0:
        raise ValueError(f"seed must be non-negative, got {master_seed}.")

    interior, candidates_examined = _accepted_interior_models(
        count,
        simulation,
        master_seed,
        max_candidate_multiplier,
    )
    atmosphere = sample_atmosphere_params(
        interior,
        seed=_seed(master_seed, 20),
        config=simulation,
    )
    mass_error = float(simulation["mass_relative_error"])
    radius_error = float(simulation["radius_relative_error"])
    if mass_error <= 0 or radius_error <= 0:
        raise ValueError("Relative mass and radius errors must be positive.")
    noisy_interior = add_observational_noise(
        interior,
        snr_M=1.0 / mass_error,
        snr_R=1.0 / radius_error,
        seed=_seed(master_seed, 30),
    )
    wavelengths = wavelength_grid(
        int(simulation["n_wavelengths"]),
        float(simulation["wavelength_min_um"]),
        float(simulation["wavelength_max_um"]),
    )
    noise_model = NoiseModel(
        noise_floor_ppm=float(simulation["noise_floor_ppm"]),
        photon_noise_ppm_at_1um=float(simulation["photon_noise_ppm_at_1um"]),
        n_transits=int(simulation["n_transits"]),
    )
    spectra = generate_analytic_spectra(
        interior,
        atmosphere,
        wavelengths,
        noise_model=noise_model,
        stellar_radius_solar=float(simulation["stellar_radius_solar"]),
        seed=_seed(master_seed, 40),
    )

    simulation_ids = interior["simulation_id"].to_numpy(dtype=np.int64)
    split_codes = assign_split_codes(
        simulation_ids,
        float(split_config["train_fraction"]),
        float(split_config["validation_fraction"]),
        float(split_config["test_fraction"]),
        seed=_seed(master_seed, 50),
    )
    scalar_uncertainties = noisy_interior[["sigma_M", "sigma_R"]].to_numpy(
        dtype=np.float64
    )
    scalar_observations = np.column_stack(
        (
            noisy_interior["M_p"].to_numpy(dtype=np.float64),
            noisy_interior["R_p"].to_numpy(dtype=np.float64),
            np.full(count, np.log(mass_error), dtype=np.float64),
            np.full(count, np.log(radius_error), dtype=np.float64),
        )
    )
    scalar_truth = interior[["M_p_true", "R_p_true"]].to_numpy(dtype=np.float64)
    targets = np.column_stack(
        (
            interior["f_water"].to_numpy(dtype=np.float64),
            atmosphere["log_X_H2O"].to_numpy(dtype=np.float64),
        )
    )
    nuisance_columns: list[np.ndarray] = []
    for name in NUISANCE_NAMES:
        source = atmosphere if name in atmosphere.columns else interior
        nuisance_columns.append(source[name].to_numpy(dtype=np.float64))
    nuisance = np.column_stack(nuisance_columns)
    atmosphere_class = (
        atmosphere["atmosphere_class"].to_numpy() == "primordial_h2he"
    ).astype(np.uint8)

    split_counts = {
        name: int(np.count_nonzero(split_codes == code))
        for name, code in SPLIT_CODES.items()
    }
    split_hashes = {
        name: _id_digest(simulation_ids[split_codes == code])
        for name, code in SPLIT_CODES.items()
    }
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "n_simulations": count,
        "n_wavelengths": int(wavelengths.size),
        "target_names": list(TARGET_NAMES),
        "target_bounds": {
            "f_water": [0.0, 1.0],
            "log_X_H2O": [
                float(simulation["log_x_h2o_min"]),
                float(simulation["log_x_h2o_max"]),
            ],
        },
        "scalar_observation_names": list(SCALAR_OBSERVATION_NAMES),
        "scalar_truth_names": list(SCALAR_TRUTH_NAMES),
        "nuisance_names": list(NUISANCE_NAMES),
        "atmosphere_class_codebook": {
            "secondary_n2": 0,
            "primordial_h2he": 1,
        },
        "split_codebook": SPLIT_CODES,
        "split_counts": split_counts,
        "split_id_sha256": split_hashes,
        "units": {
            "M_obs": "M_earth",
            "R_obs": "R_earth",
            "ln_fractional_sigma_M": "dimensionless",
            "ln_fractional_sigma_R": "dimensionless",
            "wavelengths_um": "um",
            "spectrum_depth_ppm": "ppm",
            "spectrum_uncertainty_ppm": "ppm",
        },
        "sampling": {
            "requested_accepted": count,
            "candidates_examined": candidates_examined,
            "candidates_rejected": candidates_examined - count,
            "radius_acceptance_range_earth": [
                float(simulation["radius_min_earth"]),
                float(simulation["radius_max_earth"]),
            ],
            "radius_rejection_uses": "R_p_true",
        },
        "seeds": {
            "master": master_seed,
            "atmosphere": _seed(master_seed, 20),
            "mass_radius_noise": _seed(master_seed, 30),
            "spectrum_noise": _seed(master_seed, 40),
            "split": _seed(master_seed, 50),
        },
        "simulator": {
            "interior": "analytic_additive_volume_lopez_fortney_poc",
            "spectrum": "analytic_gaussian_opacity_isothermal_chord_poc",
            "scalar_likelihood": (
                "independent Gaussian with sigma equal to the configured "
                "fraction times latent truth; only the fixed fractional "
                "precision, not latent-derived absolute sigma, is encoded "
                "as a network feature"
            ),
            "fidelity": "proof_of_concept_not_for_astrophysical_claims",
        },
        "config": _json_ready(mutable_config),
        "git_commit": git_hash(Path(__file__).resolve().parents[2]),
    }

    bundle = DatasetBundle(
        simulation_id=simulation_ids,
        split=split_codes,
        scalar_observations=scalar_observations,
        scalar_truth=scalar_truth,
        scalar_uncertainties=scalar_uncertainties,
        targets=targets,
        nuisance=nuisance,
        atmosphere_class=atmosphere_class,
        wavelengths_um=np.asarray(spectra.wavelengths_um, dtype=np.float64),
        spectrum_depth_ppm=np.asarray(spectra.observed_depth_ppm, dtype=np.float64),
        spectrum_noiseless_depth_ppm=np.asarray(
            spectra.noiseless_depth_ppm, dtype=np.float64
        ),
        spectrum_uncertainty_ppm=np.asarray(spectra.uncertainty_ppm, dtype=np.float64),
        spectrum_mask=np.ones_like(spectra.observed_depth_ppm, dtype=bool),
        manifest=manifest,
    )
    bundle.validate()
    return bundle


def _artifact_paths(path: str | Path) -> tuple[Path, Path, Path]:
    archive = Path(path)
    if archive.suffix != ".npz":
        archive = archive.with_suffix(".npz")
    return (
        archive,
        archive.with_suffix(".manifest.json"),
        archive.with_suffix(".sha256"),
    )


def save_dataset(dataset: DatasetBundle, path: str | Path) -> DatasetArtifacts:
    """Save a compressed numeric NPZ plus JSON manifest and SHA-256 sidecar."""

    dataset.validate()
    archive, manifest_path, checksum_path = _artifact_paths(path)
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **dataset.arrays())
        os.replace(temporary, archive)
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = sha256_file(archive)

    manifest = copy.deepcopy(dataset.manifest)
    manifest["archive_file"] = archive.name
    manifest["archive_sha256"] = digest
    manifest["array_schema"] = {
        name: {"shape": list(array.shape), "dtype": str(array.dtype)}
        for name, array in dataset.arrays().items()
    }
    write_json_atomic(_json_ready(manifest), manifest_path)
    checksum_temporary = checksum_path.with_suffix(checksum_path.suffix + ".tmp")
    checksum_temporary.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    os.replace(checksum_temporary, checksum_path)
    return DatasetArtifacts(archive, manifest_path, checksum_path, digest)


def load_dataset(path: str | Path, *, verify_checksum: bool = True) -> DatasetBundle:
    """Load a dataset without pickle and optionally verify both checksums."""

    archive, manifest_path, checksum_path = _artifact_paths(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_checksum:
        actual = sha256_file(archive)
        expected_manifest = str(manifest.get("archive_sha256", ""))
        expected_sidecar = checksum_path.read_text(encoding="ascii").split()[0]
        if actual != expected_manifest or actual != expected_sidecar:
            raise ValueError(
                "Dataset checksum mismatch: "
                f"actual={actual}, manifest={expected_manifest}, "
                f"sidecar={expected_sidecar}."
            )
    with np.load(archive, allow_pickle=False) as stored:
        missing = sorted(set(_ARRAY_NAMES).difference(stored.files))
        unexpected = sorted(set(stored.files).difference(_ARRAY_NAMES))
        if missing or unexpected:
            raise ValueError(
                f"Archive schema mismatch; missing={missing}, unexpected={unexpected}."
            )
        arrays = {name: np.array(stored[name], copy=True) for name in _ARRAY_NAMES}
    bundle = DatasetBundle(**arrays, manifest=manifest)
    bundle.validate()

    schema = manifest.get("array_schema", {})
    for name, array in bundle.arrays().items():
        if name in schema and (
            list(array.shape) != schema[name].get("shape")
            or str(array.dtype) != schema[name].get("dtype")
        ):
            raise ValueError(f"Array {name} does not match the manifest schema.")
    return bundle


def build_and_save_dataset(
    path: str | Path,
    config: Mapping[str, Any] | None = None,
    **build_kwargs: Any,
) -> DatasetArtifacts:
    """Build and persist a dataset in one explicit convenience call."""

    return save_dataset(build_dataset(config, **build_kwargs), path)
