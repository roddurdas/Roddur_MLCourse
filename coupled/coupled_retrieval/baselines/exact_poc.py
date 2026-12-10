"""Deterministic conditional-posterior oracle for the analytic PoC.

This module evaluates the *declared* independent-Gaussian observation
likelihood with the same analytic interior and transmission forward functions
used to create the proof-of-concept dataset.  It deliberately conditions on a
fixed value of every nuisance latent and numerically integrates only over
``(f_water, log_X_H2O)``.  It is therefore an exact-likelihood, deterministic
quadrature reference for a conditional slice, not the nuisance-marginal
posterior learned by the neural density estimator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from coupled_retrieval.data.build_dataset import NUISANCE_NAMES, DatasetBundle
from coupled_retrieval.data.generate_interior_grid import compute_mass_radius
from coupled_retrieval.data.generate_spectra import (
    NoiseModel,
    generate_analytic_spectra,
)

_LOG_TWO_PI = float(np.log(2.0 * np.pi))
_MOLECULAR_WEIGHTS = {
    "h2o": 18.01528,
    "co2": 44.0095,
    "ch4": 16.0425,
    "n2": 28.0134,
    "h2": 2.01588,
    "he": 4.002602,
}


def _finite_scalar(value: float, name: str) -> float:
    output = float(value)
    if not np.isfinite(output):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return output


def _regular_spacing(grid: np.ndarray, name: str) -> float:
    values = np.asarray(grid, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} must be a one-dimensional grid with >= 2 points.")
    if np.any(~np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing.")
    steps = np.diff(values)
    if not np.allclose(steps, steps[0], rtol=1e-10, atol=1e-14):
        raise ValueError(f"{name} must be regularly spaced midpoint coordinates.")
    return float(steps[0])


@dataclass(frozen=True)
class POCObservation:
    """One observed mass, radius, and spectrum with Gaussian uncertainties."""

    mass_earth: float
    radius_earth: float
    sigma_mass_earth: float
    sigma_radius_earth: float
    wavelengths_um: np.ndarray
    depth_ppm: np.ndarray
    sigma_depth_ppm: np.ndarray
    spectrum_mask: np.ndarray

    def __post_init__(self) -> None:
        for name in ("mass_earth", "radius_earth"):
            value = _finite_scalar(getattr(self, name), name)
            object.__setattr__(self, name, value)
        for name in ("sigma_mass_earth", "sigma_radius_earth"):
            value = _finite_scalar(getattr(self, name), name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
            object.__setattr__(self, name, value)

        wavelengths = np.asarray(self.wavelengths_um, dtype=np.float64)
        depth = np.asarray(self.depth_ppm, dtype=np.float64)
        sigma = np.asarray(self.sigma_depth_ppm, dtype=np.float64)
        mask = np.asarray(self.spectrum_mask, dtype=bool)
        if wavelengths.ndim != 1 or wavelengths.size < 2:
            raise ValueError("wavelengths_um must be a one-dimensional grid.")
        if not (wavelengths.shape == depth.shape == sigma.shape == mask.shape):
            raise ValueError(
                "Wavelength, depth, uncertainty, and mask arrays must share shape."
            )
        if np.any(~np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
            raise ValueError("wavelengths_um must be finite and positive.")
        if np.any(np.diff(wavelengths) <= 0):
            raise ValueError("wavelengths_um must be strictly increasing.")
        if not np.any(mask):
            raise ValueError("At least one spectral bin must be observed.")
        if np.any(mask & ~np.isfinite(depth)):
            raise ValueError("Observed spectral depths must be finite.")
        if np.any(mask & (~np.isfinite(sigma) | (sigma <= 0))):
            raise ValueError("Observed spectral uncertainties must be positive.")
        object.__setattr__(self, "wavelengths_um", wavelengths.copy())
        object.__setattr__(self, "depth_ppm", depth.copy())
        object.__setattr__(self, "sigma_depth_ppm", sigma.copy())
        object.__setattr__(self, "spectrum_mask", mask.copy())

    @classmethod
    def from_dataset(cls, dataset: DatasetBundle, row_index: int) -> POCObservation:
        """Extract one observation without interpreting model-feature channels.

        The Gaussian scales come from ``scalar_uncertainties``.  In particular,
        this method does not assume that any extra scalar-network feature stores
        an absolute uncertainty.
        """

        row = _checked_row_index(dataset, row_index)
        return cls(
            mass_earth=float(dataset.scalar_observations[row, 0]),
            radius_earth=float(dataset.scalar_observations[row, 1]),
            sigma_mass_earth=float(dataset.scalar_uncertainties[row, 0]),
            sigma_radius_earth=float(dataset.scalar_uncertainties[row, 1]),
            wavelengths_um=dataset.wavelengths_um,
            depth_ppm=dataset.spectrum_depth_ppm[row],
            sigma_depth_ppm=dataset.spectrum_uncertainty_ppm[row],
            spectrum_mask=dataset.spectrum_mask[row],
        )


@dataclass(frozen=True)
class FixedNuisanceState:
    """Nuisance values held fixed while the two target coordinates vary.

    ``refractory_iron_fraction`` is iron / (iron + rock).  Holding that ratio
    fixed leaves ``f_water`` free while preserving the exact four-component
    simplex. ``hhe_share_of_trace_free_bulk`` similarly preserves atmospheric
    closure as water abundance varies.
    """

    mass_earth: float
    f_hhe: float
    refractory_iron_fraction: float
    equilibrium_temperature_k: float
    incident_flux_earth: float
    age_gyr: float
    x_co2: float
    x_ch4: float
    log_cloud_pressure_bar: float
    hhe_share_of_trace_free_bulk: float
    stellar_radius_solar: float = 0.45
    radius_acceptance_min_earth: float = 1.0
    radius_acceptance_max_earth: float = 3.5
    atmosphere_class: str = "primordial_h2he"

    def __post_init__(self) -> None:
        names = (
            "mass_earth",
            "f_hhe",
            "refractory_iron_fraction",
            "equilibrium_temperature_k",
            "incident_flux_earth",
            "age_gyr",
            "x_co2",
            "x_ch4",
            "log_cloud_pressure_bar",
            "hhe_share_of_trace_free_bulk",
            "stellar_radius_solar",
            "radius_acceptance_min_earth",
            "radius_acceptance_max_earth",
        )
        for name in names:
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if not 1.0 <= self.mass_earth <= 20.0:
            raise ValueError("mass_earth must lie in the 1--20 M_earth fit domain.")
        if not 1e-4 <= self.f_hhe <= 0.20:
            raise ValueError("f_hhe must lie in the 0.0001--0.20 fit domain.")
        if not 0.0 <= self.refractory_iron_fraction <= 1.0:
            raise ValueError("refractory_iron_fraction must lie in [0, 1].")
        if self.equilibrium_temperature_k <= 0:
            raise ValueError("equilibrium_temperature_k must be positive.")
        if not 0.1 <= self.incident_flux_earth <= 1000.0:
            raise ValueError("incident_flux_earth must lie in [0.1, 1000].")
        expected_flux = (self.equilibrium_temperature_k / 278.5) ** 4
        if not np.isclose(self.incident_flux_earth, expected_flux, rtol=1e-11):
            raise ValueError(
                "incident_flux_earth must equal (equilibrium_temperature_k / "
                "278.5 K)^4 in the analytic generative model."
            )
        if not 0.1 <= self.age_gyr <= 10.0:
            raise ValueError("age_gyr must lie in [0.1, 10].")
        if self.x_co2 < 0 or self.x_ch4 < 0 or self.x_co2 + self.x_ch4 >= 1:
            raise ValueError("Fixed CO2 and CH4 VMRs must be non-negative and sum < 1.")
        if not 0.0 <= self.hhe_share_of_trace_free_bulk <= 1.0:
            raise ValueError("hhe_share_of_trace_free_bulk must lie in [0, 1].")
        share_support = {
            "primordial_h2he": (0.70, 0.99),
            "secondary_n2": (1e-4, 1e-1),
        }
        if self.atmosphere_class not in share_support:
            raise ValueError(
                "atmosphere_class must be 'primordial_h2he' or 'secondary_n2'."
            )
        share_lower, share_upper = share_support[self.atmosphere_class]
        if not share_lower <= self.hhe_share_of_trace_free_bulk <= share_upper:
            raise ValueError(
                "hhe_share_of_trace_free_bulk is outside the conditional support "
                f"for atmosphere_class={self.atmosphere_class!r}."
            )
        if self.stellar_radius_solar <= 0:
            raise ValueError("stellar_radius_solar must be positive.")
        if not (
            0 < self.radius_acceptance_min_earth < self.radius_acceptance_max_earth
        ):
            raise ValueError("Radius-acceptance bounds must satisfy 0 < min < max.")

    @property
    def solid_mass_fraction(self) -> float:
        """Total non-H/He mass fraction available to iron, rock, and water."""

        return 1.0 - self.f_hhe

    @classmethod
    def from_dataset(cls, dataset: DatasetBundle, row_index: int) -> FixedNuisanceState:
        """Recover a fixed-nuisance slice from a simulated dataset row."""

        row = _checked_row_index(dataset, row_index)
        nuisance = {
            name: float(dataset.nuisance[row, index])
            for index, name in enumerate(NUISANCE_NAMES)
        }
        refractory = nuisance["f_iron"] + nuisance["f_rock"]
        if refractory <= 0:
            raise ValueError(
                "Cannot define an iron/rock ratio for zero refractory mass."
            )
        trace_free_bulk = 1.0 - (
            float(10.0 ** dataset.targets[row, 1])
            + nuisance["X_CO2"]
            + nuisance["X_CH4"]
        )
        if trace_free_bulk <= 0:
            raise ValueError("Dataset row has no trace-free atmospheric bulk.")
        radius_bounds = dataset.manifest.get("sampling", {}).get(
            "radius_acceptance_range_earth", (1.0, 3.5)
        )
        simulation = dataset.manifest.get("config", {}).get("simulation", {})
        return cls(
            mass_earth=float(dataset.scalar_truth[row, 0]),
            f_hhe=nuisance["f_HHe"],
            refractory_iron_fraction=nuisance["f_iron"] / refractory,
            equilibrium_temperature_k=nuisance["T_eq"],
            incident_flux_earth=nuisance["incident_flux_earth"],
            age_gyr=nuisance["age_gyr"],
            x_co2=nuisance["X_CO2"],
            x_ch4=nuisance["X_CH4"],
            log_cloud_pressure_bar=nuisance["log_P_cloud"],
            hhe_share_of_trace_free_bulk=nuisance["X_H2He"] / trace_free_bulk,
            stellar_radius_solar=float(simulation.get("stellar_radius_solar", 0.45)),
            radius_acceptance_min_earth=float(radius_bounds[0]),
            radius_acceptance_max_earth=float(radius_bounds[1]),
            atmosphere_class=(
                "primordial_h2he"
                if int(dataset.atmosphere_class[row]) == 1
                else "secondary_n2"
            ),
        )


@dataclass(frozen=True)
class POCForwardPrediction:
    """Noise-free radius and transmission spectrum for target coordinates."""

    radius_earth: np.ndarray
    depth_ppm: np.ndarray


@dataclass(frozen=True)
class GridPosterior:
    """Normalized cell-constant posterior on a regular midpoint grid."""

    f_water_grid: np.ndarray
    log_x_h2o_grid: np.ndarray
    posterior_mass: np.ndarray
    log_likelihood: np.ndarray
    log_prior_unnormalized: np.ndarray
    log_normalizer: float

    def __post_init__(self) -> None:
        water = np.asarray(self.f_water_grid, dtype=np.float64)
        abundance = np.asarray(self.log_x_h2o_grid, dtype=np.float64)
        _regular_spacing(water, "f_water_grid")
        _regular_spacing(abundance, "log_x_h2o_grid")
        expected = (water.size, abundance.size)
        arrays = {
            "posterior_mass": np.asarray(self.posterior_mass, dtype=np.float64),
            "log_likelihood": np.asarray(self.log_likelihood, dtype=np.float64),
            "log_prior_unnormalized": np.asarray(
                self.log_prior_unnormalized, dtype=np.float64
            ),
        }
        for name, values in arrays.items():
            if values.shape != expected:
                raise ValueError(
                    f"{name} has shape {values.shape}; expected {expected}."
                )
            object.__setattr__(self, name, values.copy())
        mass = arrays["posterior_mass"]
        if np.any(~np.isfinite(mass)) or np.any(mass < 0):
            raise ValueError("posterior_mass must be finite and non-negative.")
        if not np.isclose(mass.sum(), 1.0, rtol=1e-11, atol=1e-13):
            raise ValueError("posterior_mass must sum to one.")
        if not np.isfinite(self.log_normalizer):
            raise ValueError("log_normalizer must be finite.")
        object.__setattr__(self, "f_water_grid", water.copy())
        object.__setattr__(self, "log_x_h2o_grid", abundance.copy())

    @classmethod
    def from_log_components(
        cls,
        f_water_grid: np.ndarray,
        log_x_h2o_grid: np.ndarray,
        log_likelihood: np.ndarray,
        log_prior_unnormalized: np.ndarray,
    ) -> GridPosterior:
        """Normalize log likelihood plus log prior using midpoint quadrature."""

        water = np.asarray(f_water_grid, dtype=np.float64)
        abundance = np.asarray(log_x_h2o_grid, dtype=np.float64)
        delta_water = _regular_spacing(water, "f_water_grid")
        delta_abundance = _regular_spacing(abundance, "log_x_h2o_grid")
        likelihood = np.asarray(log_likelihood, dtype=np.float64)
        prior = np.asarray(log_prior_unnormalized, dtype=np.float64)
        expected = (water.size, abundance.size)
        if likelihood.shape != expected or prior.shape != expected:
            raise ValueError(
                f"Log components must each have grid shape {expected}; got "
                f"{likelihood.shape} and {prior.shape}."
            )
        if np.any(np.isnan(likelihood)) or np.any(np.isnan(prior)):
            raise ValueError("Log components must not contain NaN values.")
        if np.any(np.isposinf(likelihood)) or np.any(np.isposinf(prior)):
            raise ValueError("Log components must not contain positive infinity.")
        log_unnormalized = likelihood + prior
        finite = np.isfinite(log_unnormalized)
        if not np.any(finite):
            raise ValueError("Posterior has zero finite mass on the supplied grid.")
        log_mass_normalizer = float(logsumexp(log_unnormalized[finite]))
        mass = np.zeros(expected, dtype=np.float64)
        mass[finite] = np.exp(log_unnormalized[finite] - log_mass_normalizer)
        log_integral = log_mass_normalizer + np.log(delta_water * delta_abundance)
        return cls(water, abundance, mass, likelihood, prior, log_integral)

    @property
    def cell_area(self) -> float:
        """Area represented by each regular midpoint cell."""

        return _regular_spacing(self.f_water_grid, "f_water_grid") * _regular_spacing(
            self.log_x_h2o_grid, "log_x_h2o_grid"
        )

    @property
    def posterior_density(self) -> np.ndarray:
        """Physical-coordinate density whose midpoint integral is one."""

        return self.posterior_mass / self.cell_area

    @property
    def mean(self) -> np.ndarray:
        """Posterior means in ``(f_water, log_X_H2O)`` order."""

        water_mesh, abundance_mesh = np.meshgrid(
            self.f_water_grid, self.log_x_h2o_grid, indexing="ij"
        )
        return np.array(
            [
                np.sum(self.posterior_mass * water_mesh),
                np.sum(self.posterior_mass * abundance_mesh),
            ]
        )

    @property
    def covariance(self) -> np.ndarray:
        """Two-by-two covariance of the gridded posterior."""

        water_mesh, abundance_mesh = np.meshgrid(
            self.f_water_grid, self.log_x_h2o_grid, indexing="ij"
        )
        centered = np.stack(
            (water_mesh - self.mean[0], abundance_mesh - self.mean[1]), axis=-1
        )
        return np.einsum(
            "ij,ija,ijb->ab", self.posterior_mass, centered, centered, optimize=True
        )

    @property
    def map_estimate(self) -> np.ndarray:
        """Center of the highest-posterior-mass grid cell."""

        row, column = np.unravel_index(
            int(np.argmax(self.posterior_mass)), self.posterior_mass.shape
        )
        return np.array([self.f_water_grid[row], self.log_x_h2o_grid[column]])

    @staticmethod
    def _histogram_quantile(
        grid: np.ndarray, marginal_mass: np.ndarray, quantile: float
    ) -> float:
        step = _regular_spacing(grid, "marginal_grid")
        cumulative = np.cumsum(marginal_mass)
        index = min(
            int(np.searchsorted(cumulative, quantile, side="right")), grid.size - 1
        )
        mass = marginal_mass[index]
        previous = cumulative[index - 1] if index else 0.0
        fraction = 0.5 if mass <= 0 else (quantile - previous) / mass
        fraction = float(np.clip(fraction, 0.0, 1.0))
        return float(grid[index] - 0.5 * step + fraction * step)

    def credible_intervals(self, level: float = 0.68) -> dict[str, tuple[float, float]]:
        """Return equal-tail intervals under the cell-constant approximation."""

        if not 0 < level < 1:
            raise ValueError(
                f"level must lie strictly between zero and one, got {level}."
            )
        tail = 0.5 * (1.0 - level)
        water_mass = self.posterior_mass.sum(axis=1)
        abundance_mass = self.posterior_mass.sum(axis=0)
        return {
            "f_water": (
                self._histogram_quantile(self.f_water_grid, water_mass, tail),
                self._histogram_quantile(self.f_water_grid, water_mass, 1.0 - tail),
            ),
            "log_X_H2O": (
                self._histogram_quantile(self.log_x_h2o_grid, abundance_mass, tail),
                self._histogram_quantile(
                    self.log_x_h2o_grid, abundance_mass, 1.0 - tail
                ),
            ),
        }

    def sample(
        self, n_samples: int, seed: int = 0, *, jitter_within_cells: bool = True
    ) -> np.ndarray:
        """Draw reproducible samples from the cell-constant grid approximation."""

        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}.")
        generator = np.random.default_rng(seed)
        flat = generator.choice(
            self.posterior_mass.size,
            size=int(n_samples),
            replace=True,
            p=self.posterior_mass.ravel(),
        )
        water_index, abundance_index = np.unravel_index(flat, self.posterior_mass.shape)
        output = np.column_stack(
            (self.f_water_grid[water_index], self.log_x_h2o_grid[abundance_index])
        )
        if jitter_within_cells:
            steps = np.array(
                [
                    _regular_spacing(self.f_water_grid, "f_water_grid"),
                    _regular_spacing(self.log_x_h2o_grid, "log_x_h2o_grid"),
                ]
            )
            output += generator.uniform(-0.5, 0.5, size=output.shape) * steps
        return output


class ConditionalPOCOracle:
    """Two-dimensional conditional slice of the analytic PoC posterior."""

    def __init__(
        self,
        observation: POCObservation,
        nuisance: FixedNuisanceState,
        *,
        log_x_h2o_bounds: tuple[float, float] = (-6.0, -1.0),
    ) -> None:
        lower, upper = (float(value) for value in log_x_h2o_bounds)
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError("log_x_h2o_bounds must contain finite lower < upper.")
        if 10.0**upper + nuisance.x_co2 + nuisance.x_ch4 >= 1.0:
            raise ValueError("Abundance support violates atmospheric VMR closure.")
        self.observation = observation
        self.nuisance = nuisance
        self.log_x_h2o_bounds = (lower, upper)

    @classmethod
    def from_dataset(
        cls, dataset: DatasetBundle, row_index: int
    ) -> ConditionalPOCOracle:
        """Build a conditional slice at the nuisance truth of one dataset row."""

        row = _checked_row_index(dataset, row_index)
        bounds = dataset.manifest.get("target_bounds", {}).get(
            "log_X_H2O", (-6.0, -1.0)
        )
        return cls(
            POCObservation.from_dataset(dataset, row),
            FixedNuisanceState.from_dataset(dataset, row),
            log_x_h2o_bounds=(float(bounds[0]), float(bounds[1])),
        )

    def _basic_support_mask(self, targets: np.ndarray) -> np.ndarray:
        water = targets[:, 0]
        log_abundance = targets[:, 1]
        lower, upper = self.log_x_h2o_bounds
        trace_sum = 10.0**log_abundance + self.nuisance.x_co2 + self.nuisance.x_ch4
        return (
            (water >= 0.0)
            & (water <= self.nuisance.solid_mass_fraction)
            & (log_abundance >= lower)
            & (log_abundance <= upper)
            & (trace_sum < 1.0)
        )

    def _interior_frame(self, targets: np.ndarray) -> pd.DataFrame:
        water = targets[:, 0]
        refractory = self.nuisance.solid_mass_fraction - water
        iron = refractory * self.nuisance.refractory_iron_fraction
        rock = refractory - iron
        count = targets.shape[0]
        return pd.DataFrame(
            {
                "simulation_id": np.arange(count, dtype=np.int64),
                "M_p_true": np.full(count, self.nuisance.mass_earth),
                "f_iron": iron,
                "f_rock": rock,
                "f_water": water,
                "f_HHe": np.full(count, self.nuisance.f_hhe),
                "T_eq": np.full(count, self.nuisance.equilibrium_temperature_k),
                "incident_flux_earth": np.full(
                    count, self.nuisance.incident_flux_earth
                ),
                "age_gyr": np.full(count, self.nuisance.age_gyr),
            }
        )

    def _atmosphere_frame(self, targets: np.ndarray) -> pd.DataFrame:
        count = targets.shape[0]
        x_h2o = 10.0 ** targets[:, 1]
        x_co2 = np.full(count, self.nuisance.x_co2)
        x_ch4 = np.full(count, self.nuisance.x_ch4)
        trace_free = 1.0 - x_h2o - x_co2 - x_ch4
        x_hhe = trace_free * self.nuisance.hhe_share_of_trace_free_bulk
        x_h2 = 0.85 * x_hhe
        x_he = 0.15 * x_hhe
        x_n2 = trace_free - x_hhe
        mean_molecular_weight = (
            x_h2o * _MOLECULAR_WEIGHTS["h2o"]
            + x_co2 * _MOLECULAR_WEIGHTS["co2"]
            + x_ch4 * _MOLECULAR_WEIGHTS["ch4"]
            + x_n2 * _MOLECULAR_WEIGHTS["n2"]
            + x_h2 * _MOLECULAR_WEIGHTS["h2"]
            + x_he * _MOLECULAR_WEIGHTS["he"]
        )
        return pd.DataFrame(
            {
                "simulation_id": np.arange(count, dtype=np.int64),
                "X_H2O": x_h2o,
                "X_CO2": x_co2,
                "X_CH4": x_ch4,
                "X_N2": x_n2,
                "X_H2": x_h2,
                "X_He": x_he,
                "X_H2He": x_hhe,
                "mu_g_mol": mean_molecular_weight,
                "log_P_cloud": np.full(count, self.nuisance.log_cloud_pressure_bar),
            }
        )

    @staticmethod
    def _target_array(targets: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
        values = np.asarray(targets, dtype=np.float64)
        if values.shape[-1:] != (2,):
            raise ValueError(
                f"targets must have final dimension two, got shape {values.shape}."
            )
        if np.any(~np.isfinite(values)):
            raise ValueError("targets must contain only finite values.")
        if values.size == 0:
            raise ValueError("targets must contain at least one coordinate pair.")
        return values.reshape(-1, 2), values.shape[:-1]

    def predict(
        self, targets: np.ndarray, *, chunk_size: int = 4096
    ) -> POCForwardPrediction:
        """Evaluate the same noise-free analytic simulator used by the dataset."""

        flat, leading_shape = self._target_array(targets)
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if not np.all(self._basic_support_mask(flat)):
            raise ValueError("targets lie outside physical target or VMR support.")
        radii = np.empty(flat.shape[0], dtype=np.float64)
        depths = np.empty(
            (flat.shape[0], self.observation.wavelengths_um.size), dtype=np.float64
        )
        for start in range(0, flat.shape[0], chunk_size):
            stop = min(start + chunk_size, flat.shape[0])
            chunk = flat[start:stop]
            interior = compute_mass_radius(self._interior_frame(chunk))
            atmosphere = self._atmosphere_frame(chunk)
            spectrum = generate_analytic_spectra(
                interior,
                atmosphere,
                self.observation.wavelengths_um,
                noise_model=NoiseModel(
                    noise_floor_ppm=0.0,
                    photon_noise_ppm_at_1um=0.0,
                    n_transits=1,
                ),
                stellar_radius_solar=self.nuisance.stellar_radius_solar,
                seed=0,
            )
            radii[start:stop] = interior["R_p_true"].to_numpy(dtype=np.float64)
            depths[start:stop] = spectrum.noiseless_depth_ppm
        return POCForwardPrediction(
            radius_earth=radii.reshape(leading_shape),
            depth_ppm=depths.reshape(
                (*leading_shape, self.observation.wavelengths_um.size)
            ),
        )

    def log_likelihood(
        self, targets: np.ndarray, *, chunk_size: int = 4096
    ) -> np.ndarray:
        """Evaluate the fully normalized independent-Gaussian log likelihood."""

        flat, leading_shape = self._target_array(targets)
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        output = np.full(flat.shape[0], -np.inf, dtype=np.float64)
        valid_positions = np.flatnonzero(self._basic_support_mask(flat))
        if valid_positions.size == 0:
            return output.reshape(leading_shape)
        observation = self.observation
        mass_term = -0.5 * (
            (
                (observation.mass_earth - self.nuisance.mass_earth)
                / observation.sigma_mass_earth
            )
            ** 2
            + _LOG_TWO_PI
            + 2.0 * np.log(observation.sigma_mass_earth)
        )
        mask = observation.spectrum_mask
        observed_depth = observation.depth_ppm[mask]
        sigma_depth = observation.sigma_depth_ppm[mask]
        spectral_constant = _LOG_TWO_PI + 2.0 * np.log(sigma_depth)
        for start in range(0, valid_positions.size, chunk_size):
            positions = valid_positions[start : start + chunk_size]
            prediction = self.predict(flat[positions], chunk_size=chunk_size)
            radius_residual = (
                observation.radius_earth - prediction.radius_earth
            ) / observation.sigma_radius_earth
            radius_term = -0.5 * (
                radius_residual**2
                + _LOG_TWO_PI
                + 2.0 * np.log(observation.sigma_radius_earth)
            )
            spectral_residual = (
                observed_depth[None, :] - prediction.depth_ppm[:, mask]
            ) / sigma_depth[None, :]
            spectral_term = -0.5 * np.sum(
                spectral_residual**2 + spectral_constant[None, :], axis=1
            )
            output[positions] = mass_term + radius_term + spectral_term
        return output.reshape(leading_shape)

    def in_prior_support(self, targets: np.ndarray) -> np.ndarray:
        """Return whether points satisfy target, closure, and selection support."""

        return np.isfinite(self.log_prior_unnormalized(targets))

    def log_prior_unnormalized(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the target prior including the dataset's radius selection.

        Given fixed ``f_HHe`` and fixed iron/(iron+rock), the Dirichlet(1,1,1)
        solid prior implies a scaled Beta(1,2) density for ``f_water``.  The
        water log-VMR prior is uniform.  The normalization change induced by
        radius rejection is intentionally left to numerical quadrature.
        """

        flat, leading_shape = self._target_array(targets)
        output = np.full(flat.shape[0], -np.inf, dtype=np.float64)
        valid_positions = np.flatnonzero(self._basic_support_mask(flat))
        if valid_positions.size == 0:
            return output.reshape(leading_shape)
        valid_targets = flat[valid_positions]
        interior = compute_mass_radius(self._interior_frame(valid_targets))
        radius = interior["R_p_true"].to_numpy(dtype=np.float64)
        accepted = (radius >= self.nuisance.radius_acceptance_min_earth) & (
            radius <= self.nuisance.radius_acceptance_max_earth
        )
        positions = valid_positions[accepted]
        if positions.size:
            water = flat[positions, 0]
            solid = self.nuisance.solid_mass_fraction
            relative_water = water / solid
            positive_density = relative_water < 1.0
            positions = positions[positive_density]
            relative_water = relative_water[positive_density]
            lower, upper = self.log_x_h2o_bounds
            output[positions] = (
                np.log(2.0 / solid) + np.log1p(-relative_water) - np.log(upper - lower)
            )
        return output.reshape(leading_shape)

    def _grid_coordinates(
        self, n_f_water: int, n_log_x_h2o: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if int(n_f_water) != n_f_water or int(n_log_x_h2o) != n_log_x_h2o:
            raise ValueError("Quadrature cell counts must be integers.")
        if n_f_water < 2 or n_log_x_h2o < 2:
            raise ValueError(
                "Each quadrature dimension must contain at least two cells."
            )
        water_edges = np.linspace(
            0.0, self.nuisance.solid_mass_fraction, int(n_f_water) + 1
        )
        abundance_edges = np.linspace(
            self.log_x_h2o_bounds[0],
            self.log_x_h2o_bounds[1],
            int(n_log_x_h2o) + 1,
        )
        water = 0.5 * (water_edges[:-1] + water_edges[1:])
        abundance = 0.5 * (abundance_edges[:-1] + abundance_edges[1:])
        water_mesh, abundance_mesh = np.meshgrid(water, abundance, indexing="ij")
        targets = np.stack((water_mesh, abundance_mesh), axis=-1)
        return water, abundance, targets

    def evaluate_grid(
        self,
        n_f_water: int = 201,
        n_log_x_h2o: int = 201,
        *,
        chunk_size: int = 4096,
    ) -> GridPosterior:
        """Compute and normalize the conditional posterior by midpoint quadrature."""

        water, abundance, targets = self._grid_coordinates(n_f_water, n_log_x_h2o)
        likelihood = self.log_likelihood(targets, chunk_size=chunk_size)
        prior = self.log_prior_unnormalized(targets)
        return GridPosterior.from_log_components(water, abundance, likelihood, prior)

    def evaluate_prior_grid(
        self, n_f_water: int = 201, n_log_x_h2o: int = 201
    ) -> GridPosterior:
        """Normalize the selected target prior on the same quadrature grid."""

        water, abundance, targets = self._grid_coordinates(n_f_water, n_log_x_h2o)
        prior = self.log_prior_unnormalized(targets)
        return GridPosterior.from_log_components(
            water, abundance, np.zeros_like(prior), prior
        )


def _checked_row_index(dataset: DatasetBundle, row_index: int) -> int:
    row = int(row_index)
    if row != row_index or row < 0 or row >= dataset.simulation_id.size:
        raise IndexError(
            f"row_index {row_index!r} is outside [0, {dataset.simulation_id.size})."
        )
    return row
