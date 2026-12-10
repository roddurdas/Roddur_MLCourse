"""NumPy-only preprocessing for observations and bounded posterior targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from coupled_retrieval.data.build_dataset import SPLIT_CODES, DatasetBundle


def _as_float_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return array


def _sigmoid(values: np.ndarray) -> np.ndarray:
    output = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


@dataclass(frozen=True)
class BoundedLogitTransform:
    """Bounded logit followed by train-set standardization.

    For physical coordinate ``theta`` with bounds ``(a, b)``, the transform is
    ``u = logit((theta-a)/(b-a))`` and ``z = (u-mean)/scale``. Values exactly on
    a bound are clipped to ``epsilon`` solely for numerical safety; values
    outside support are rejected.
    """

    lower: np.ndarray
    upper: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        mean = np.asarray(self.mean, dtype=np.float64)
        scale = np.asarray(self.scale, dtype=np.float64)
        if lower.ndim != 1 or not (
            lower.shape == upper.shape == mean.shape == scale.shape
        ):
            raise ValueError("Bounds and standardization vectors must share 1-D shape.")
        if np.any(~np.isfinite(np.concatenate((lower, upper, mean, scale)))):
            raise ValueError("Transform parameters must be finite.")
        if np.any(lower >= upper) or np.any(scale <= 0):
            raise ValueError("Transform requires lower < upper and positive scales.")
        if not 0 < self.epsilon < 0.5:
            raise ValueError("epsilon must lie strictly between zero and 0.5.")

    @classmethod
    def fit(
        cls,
        physical_targets: np.ndarray,
        lower: np.ndarray | tuple[float, ...],
        upper: np.ndarray | tuple[float, ...],
        epsilon: float = 1e-6,
    ) -> BoundedLogitTransform:
        """Fit transformed-coordinate location and scale on training targets."""

        targets = _as_float_array(physical_targets, "physical_targets")
        lower_array = np.asarray(lower, dtype=np.float64)
        upper_array = np.asarray(upper, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1:] != lower_array.shape:
            raise ValueError(
                f"physical_targets has shape {targets.shape}; expected [N, "
                f"{lower_array.size}]."
            )
        unstandardized = cls(
            lower_array,
            upper_array,
            np.zeros_like(lower_array),
            np.ones_like(lower_array),
            epsilon,
        )._logit(targets)
        mean = unstandardized.mean(axis=0)
        scale = unstandardized.std(axis=0, ddof=0)
        scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
        return cls(lower_array, upper_array, mean, scale, epsilon)

    def _logit(self, physical_targets: np.ndarray) -> np.ndarray:
        targets = np.asarray(physical_targets, dtype=np.float64)
        if targets.shape[-1:] != self.lower.shape:
            raise ValueError(
                f"Last target dimension is {targets.shape[-1:]}; "
                f"expected {self.lower.shape}."
            )
        if np.any(~np.isfinite(targets)):
            raise ValueError("physical_targets must be finite.")
        if np.any((targets < self.lower) | (targets > self.upper)):
            raise ValueError("physical_targets lie outside configured bounds.")
        fraction = (targets - self.lower) / (self.upper - self.lower)
        fraction = np.clip(fraction, self.epsilon, 1.0 - self.epsilon)
        return np.log(fraction) - np.log1p(-fraction)

    def transform(self, physical_targets: np.ndarray) -> np.ndarray:
        """Map physical targets to standardized unconstrained coordinates."""

        return (self._logit(physical_targets) - self.mean) / self.scale

    forward = transform

    def inverse(self, transformed_targets: np.ndarray) -> np.ndarray:
        """Map standardized unconstrained coordinates to physical support."""

        transformed = np.asarray(transformed_targets, dtype=np.float64)
        if transformed.shape[-1:] != self.lower.shape:
            raise ValueError(
                f"Last target dimension is {transformed.shape[-1:]}; "
                f"expected {self.lower.shape}."
            )
        if np.any(~np.isfinite(transformed)):
            raise ValueError("transformed_targets must be finite.")
        fraction = _sigmoid(transformed * self.scale + self.mean)
        return self.lower + (self.upper - self.lower) * fraction

    def log_abs_det_jacobian(self, physical_targets: np.ndarray) -> np.ndarray:
        """Return ``log |dz/dtheta|`` summed over target dimensions."""

        targets = np.asarray(physical_targets, dtype=np.float64)
        self._logit(targets)  # Validate shape, finiteness, and support.
        fraction = (targets - self.lower) / (self.upper - self.lower)
        fraction = np.clip(fraction, self.epsilon, 1.0 - self.epsilon)
        per_dimension = (
            -np.log(self.scale)
            - np.log(self.upper - self.lower)
            - np.log(fraction)
            - np.log1p(-fraction)
        )
        return per_dimension.sum(axis=-1)

    def physical_log_prob(
        self,
        transformed_log_prob: np.ndarray | float,
        physical_targets: np.ndarray,
    ) -> np.ndarray:
        """Convert a density in standardized coordinates to physical density."""

        log_prob = np.asarray(transformed_log_prob, dtype=np.float64)
        jacobian = self.log_abs_det_jacobian(physical_targets)
        try:
            return log_prob + jacobian
        except ValueError as error:
            raise ValueError(
                f"log_prob shape {log_prob.shape} cannot broadcast with target "
                f"batch shape {jacobian.shape}."
            ) from error

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable checkpoint representation."""

        return {
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "epsilon": self.epsilon,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BoundedLogitTransform:
        """Restore a transform from :meth:`to_dict`."""

        return cls(
            lower=np.asarray(payload["lower"], dtype=np.float64),
            upper=np.asarray(payload["upper"], dtype=np.float64),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            epsilon=float(payload["epsilon"]),
        )


# Concise compatibility name used by the model/training API.
TargetTransform = BoundedLogitTransform


def physical_log_prob(
    transformed_log_prob: np.ndarray | float,
    physical_targets: np.ndarray,
    transform: BoundedLogitTransform,
) -> np.ndarray:
    """Functional wrapper for physical-space density conversion."""

    return transform.physical_log_prob(transformed_log_prob, physical_targets)


def _location_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.any(~np.isfinite(values)):
        raise ValueError("Values used to fit a standardizer must be finite.")
    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    # A column that is mathematically constant can acquire an O(eps*|mean|)
    # variance through floating-point accumulation. Dividing by that numerical
    # residue would turn a constant covariate into a spurious O(1) feature.
    numerical_floor = np.sqrt(np.finfo(np.float64).eps) * np.maximum(np.abs(mean), 1.0)
    scale = np.where(scale > numerical_floor, scale, 1.0)
    return mean, scale


def _masked_location_scale(
    values: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if values.shape != mask.shape or values.ndim != 2:
        raise ValueError("Masked values and mask must share shape [N, L].")
    count = mask.sum(axis=0)
    safe_values = np.where(mask, values, 0.0)
    mean = np.divide(
        safe_values.sum(axis=0),
        count,
        out=np.zeros(values.shape[1], dtype=np.float64),
        where=count > 0,
    )
    centered = np.where(mask, values - mean, 0.0)
    variance = np.divide(
        np.square(centered).sum(axis=0),
        count,
        out=np.ones(values.shape[1], dtype=np.float64),
        where=count > 0,
    )
    scale = np.sqrt(variance)
    numerical_floor = np.sqrt(np.finfo(np.float64).eps) * np.maximum(np.abs(mean), 1.0)
    scale = np.where(scale > numerical_floor, scale, 1.0)
    return mean, scale


@dataclass(frozen=True)
class PreprocessedBatch:
    """Model-ready NumPy arrays with explicit mask and wavelength channels."""

    simulation_id: np.ndarray
    scalar_features: np.ndarray
    spectrum_channels: np.ndarray
    wavelengths: np.ndarray
    mask: np.ndarray
    targets: np.ndarray


@dataclass(frozen=True)
class DatasetPreprocessor:
    """Train-fitted observation scalers and bounded target transform."""

    scalar_mean: np.ndarray
    scalar_scale: np.ndarray
    spectrum_mean: np.ndarray
    spectrum_scale: np.ndarray
    log_uncertainty_mean: np.ndarray
    log_uncertainty_scale: np.ndarray
    log_wavelength_mean: float
    log_wavelength_scale: float
    target_transform: BoundedLogitTransform

    @classmethod
    def fit(
        cls,
        dataset: DatasetBundle,
        *,
        target_epsilon: float = 1e-6,
    ) -> DatasetPreprocessor:
        """Fit every learned statistic on the immutable training split only."""

        dataset.validate()
        train = dataset.indices("train")
        if train.size == 0:
            raise ValueError("Cannot fit preprocessing without training rows.")
        scalar_mean, scalar_scale = _location_scale(dataset.scalar_observations[train])

        depth = np.asarray(dataset.spectrum_depth_ppm[train], dtype=np.float64)
        uncertainty = np.asarray(
            dataset.spectrum_uncertainty_ppm[train], dtype=np.float64
        )
        supplied_mask = np.asarray(dataset.spectrum_mask[train], dtype=bool)
        effective_mask = (
            supplied_mask
            & np.isfinite(depth)
            & np.isfinite(uncertainty)
            & (uncertainty > 0)
        )
        spectrum_mean, spectrum_scale = _masked_location_scale(depth, effective_mask)
        safe_log_uncertainty = np.zeros_like(uncertainty)
        np.log(
            uncertainty,
            out=safe_log_uncertainty,
            where=np.isfinite(uncertainty) & (uncertainty > 0),
        )
        log_uncertainty_mean, log_uncertainty_scale = _masked_location_scale(
            safe_log_uncertainty, effective_mask
        )

        wavelengths = np.asarray(dataset.wavelengths_um, dtype=np.float64)
        log_wavelength = np.log(wavelengths)
        wavelength_mean = float(log_wavelength.mean())
        wavelength_scale = float(log_wavelength.std(ddof=0))
        if wavelength_scale <= np.finfo(np.float64).eps:
            wavelength_scale = 1.0

        bounds = dataset.manifest.get("target_bounds", {})
        lower = np.asarray(
            [bounds.get("f_water", [0.0, 1.0])[0], bounds["log_X_H2O"][0]],
            dtype=np.float64,
        )
        upper = np.asarray(
            [bounds.get("f_water", [0.0, 1.0])[1], bounds["log_X_H2O"][1]],
            dtype=np.float64,
        )
        target_transform = BoundedLogitTransform.fit(
            dataset.targets[train], lower, upper, target_epsilon
        )
        return cls(
            scalar_mean,
            scalar_scale,
            spectrum_mean,
            spectrum_scale,
            log_uncertainty_mean,
            log_uncertainty_scale,
            wavelength_mean,
            wavelength_scale,
            target_transform,
        )

    def transform_observations(
        self,
        scalar_observations: np.ndarray,
        spectrum_depth_ppm: np.ndarray,
        spectrum_uncertainty_ppm: np.ndarray,
        spectrum_mask: np.ndarray,
        wavelengths_um: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Standardize observations and fill every invalid spectral entry by zero.

        Returns:
            Scalar features ``[N, 4]``, spectrum channels ``[N, 4, L]``
            containing standardized depth, standardized log uncertainty, the
            effective mask, and normalized log wavelength; normalized log
            wavelengths ``[L]`` separately for audit/plotting; and the boolean
            effective mask ``[N, L]``.
        """

        scalars = np.asarray(scalar_observations, dtype=np.float64)
        depth = np.asarray(spectrum_depth_ppm, dtype=np.float64)
        uncertainty = np.asarray(spectrum_uncertainty_ppm, dtype=np.float64)
        supplied_mask = np.asarray(spectrum_mask, dtype=bool)
        wavelengths = np.asarray(wavelengths_um, dtype=np.float64)
        if scalars.ndim != 2 or scalars.shape[1] != self.scalar_mean.size:
            raise ValueError("scalar_observations must have shape [N, 4].")
        if np.any(~np.isfinite(scalars)):
            raise ValueError("Scalar observations must be finite.")
        if not (depth.shape == uncertainty.shape == supplied_mask.shape):
            raise ValueError("Depth, uncertainty, and mask must share shape [N, L].")
        if depth.ndim != 2 or depth.shape[0] != scalars.shape[0]:
            raise ValueError("Spectra must have shape [N, L] matching scalar rows.")
        if wavelengths.shape != (depth.shape[1],):
            raise ValueError("wavelengths_um must have shape [L].")
        if (
            np.any(~np.isfinite(wavelengths))
            or np.any(wavelengths <= 0)
            or np.any(np.diff(wavelengths) <= 0)
        ):
            raise ValueError("wavelengths_um must be finite, positive, and increasing.")
        if self.spectrum_mean.shape != (depth.shape[1],):
            raise ValueError(
                "Input wavelength count differs from fitted preprocessing."
            )

        effective_mask = (
            supplied_mask
            & np.isfinite(depth)
            & np.isfinite(uncertainty)
            & (uncertainty > 0)
        )
        scalar_features = (scalars - self.scalar_mean) / self.scalar_scale
        depth_features = np.zeros_like(depth)
        standardized_depth = (depth - self.spectrum_mean) / self.spectrum_scale
        depth_features[effective_mask] = standardized_depth[effective_mask]

        log_uncertainty = np.zeros_like(uncertainty)
        np.log(
            uncertainty,
            out=log_uncertainty,
            where=np.isfinite(uncertainty) & (uncertainty > 0),
        )
        uncertainty_features = np.zeros_like(uncertainty)
        standardized_uncertainty = (
            log_uncertainty - self.log_uncertainty_mean
        ) / self.log_uncertainty_scale
        uncertainty_features[effective_mask] = standardized_uncertainty[effective_mask]
        wavelength_features = (
            np.log(wavelengths) - self.log_wavelength_mean
        ) / self.log_wavelength_scale
        wavelength_channel = np.broadcast_to(wavelength_features, depth.shape).copy()
        spectrum_channels = np.stack(
            (
                depth_features,
                uncertainty_features,
                effective_mask.astype(np.float64),
                wavelength_channel,
            ),
            axis=1,
        )
        return (
            scalar_features,
            spectrum_channels,
            wavelength_features,
            effective_mask,
        )

    def transform_dataset(
        self, dataset: DatasetBundle, split: str | None = None
    ) -> PreprocessedBatch:
        """Transform all rows or one named split without refitting state."""

        dataset.validate()
        if split is None:
            indices = np.arange(dataset.simulation_id.size)
        else:
            if split not in SPLIT_CODES:
                raise ValueError(
                    f"Unknown split {split!r}; expected one of {tuple(SPLIT_CODES)}."
                )
            indices = dataset.indices(split)
        scalar, spectrum, wavelengths, mask = self.transform_observations(
            dataset.scalar_observations[indices],
            dataset.spectrum_depth_ppm[indices],
            dataset.spectrum_uncertainty_ppm[indices],
            dataset.spectrum_mask[indices],
            dataset.wavelengths_um,
        )
        return PreprocessedBatch(
            simulation_id=dataset.simulation_id[indices].copy(),
            scalar_features=scalar,
            spectrum_channels=spectrum,
            wavelengths=wavelengths,
            mask=mask,
            targets=self.target_transform.transform(dataset.targets[indices]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe checkpoint representation."""

        return {
            "scalar_mean": self.scalar_mean.tolist(),
            "scalar_scale": self.scalar_scale.tolist(),
            "spectrum_mean": self.spectrum_mean.tolist(),
            "spectrum_scale": self.spectrum_scale.tolist(),
            "log_uncertainty_mean": self.log_uncertainty_mean.tolist(),
            "log_uncertainty_scale": self.log_uncertainty_scale.tolist(),
            "log_wavelength_mean": self.log_wavelength_mean,
            "log_wavelength_scale": self.log_wavelength_scale,
            "target_transform": self.target_transform.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetPreprocessor:
        """Restore preprocessing state from :meth:`to_dict`."""

        return cls(
            scalar_mean=np.asarray(payload["scalar_mean"], dtype=np.float64),
            scalar_scale=np.asarray(payload["scalar_scale"], dtype=np.float64),
            spectrum_mean=np.asarray(payload["spectrum_mean"], dtype=np.float64),
            spectrum_scale=np.asarray(payload["spectrum_scale"], dtype=np.float64),
            log_uncertainty_mean=np.asarray(
                payload["log_uncertainty_mean"], dtype=np.float64
            ),
            log_uncertainty_scale=np.asarray(
                payload["log_uncertainty_scale"], dtype=np.float64
            ),
            log_wavelength_mean=float(payload["log_wavelength_mean"]),
            log_wavelength_scale=float(payload["log_wavelength_scale"]),
            target_transform=BoundedLogitTransform.from_dict(
                payload["target_transform"]
            ),
        )


def fit_preprocessor(
    dataset: DatasetBundle, *, target_epsilon: float = 1e-6
) -> DatasetPreprocessor:
    """Functional train-only wrapper around :meth:`DatasetPreprocessor.fit`."""

    return DatasetPreprocessor.fit(dataset, target_epsilon=target_epsilon)
