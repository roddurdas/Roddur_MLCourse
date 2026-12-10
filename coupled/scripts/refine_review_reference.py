"""Reference convergence follow-up with exact inactive-variable integration."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dynesty
import numpy as np
from dynesty.internal_samplers import RSliceSampler
from dynesty.utils import resample_equal
from run_review_study import EDGES, ROOT, SIGMA

from coupled_retrieval.data.generate_spectra import molecular_templates
from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.review_model import accepted_prior, log_likelihood
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic


class CompiledLikelihood:
    def __init__(self, observation, wave, response, sigma):
        self.wave = wave
        self.observation = np.ascontiguousarray(observation, dtype=np.float64)
        self.response = np.ascontiguousarray(response, dtype=np.float64)
        self.sigma = np.ascontiguousarray(sigma, dtype=np.float64)
        templates = molecular_templates(wave)
        self.templates = np.ascontiguousarray(
            [templates[k] for k in ("H2O", "CO2", "CH4")]
        )
        self.rayleigh = np.ascontiguousarray((wave / 0.6) ** (-4))
        source = (
            Path(__file__).resolve().parents[1]
            / "coupled_retrieval/baselines/review_likelihood.cpp"
        )
        library = ROOT / "source/review_likelihood.so"
        if not library.exists():
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(library),
                ],
                check=True,
            )
        self.lib = ctypes.CDLL(str(library))
        self.function = self.lib.review_loglike
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.function.argtypes = [pointer] * 6 + [ctypes.c_int, ctypes.c_int]
        self.function.restype = ctypes.c_double

    def full(self, unit):
        return self.function(
            np.ascontiguousarray(unit, dtype=np.float64),
            self.observation,
            self.templates,
            self.response,
            self.sigma,
            self.rayleigh,
            len(self.wave),
            len(self.sigma),
        )

    def __call__(self, reduced):
        unit = np.full(13, 0.5)
        unit[:10] = reduced[:10]
        unit[12] = reduced[10]
        return self.full(unit)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("lib", None)
        state.pop("function", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lib = ctypes.CDLL(str(ROOT / "source/review_likelihood.so"))
        self.function = self.lib.review_loglike
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.function.argtypes = [pointer] * 6 + [ctypes.c_int, ctypes.c_int]
        self.function.restype = ctypes.c_double


def prior_transform(unit):
    return 1e-7 + (1 - 2e-7) * unit


def validate():
    design = np.load(ROOT / "data/design.npz")
    obs = np.r_[design["scalars"][-2000, :2], design["analytic"][-2000]]
    wave = np.geomspace(0.6, 5.3, 1000)
    response = bin_response_matrix(wave, EDGES[:-1], EDGES[1:])
    function = CompiledLikelihood(obs, wave, response, SIGMA)
    points = accepted_prior(1000, 813)
    points = np.concatenate((points, design["unit"][-2000:-1990]))
    start = time.perf_counter()
    expected = np.array([log_likelihood(u, obs, wave, response, SIGMA) for u in points])
    python_seconds = time.perf_counter() - start
    start = time.perf_counter()
    actual = np.array([function.full(u) for u in points])
    compiled_seconds = time.perf_counter() - start
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-8)
    write_json_atomic(
        dict(
            points=len(points),
            max_absolute_log_likelihood_difference=float(abs(actual - expected).max()),
            python_seconds=python_seconds,
            compiled_seconds=compiled_seconds,
            numerical_equivalence_pass=True,
            compiler="g++ -O3 -std=c++17 -shared -fPIC; no fast-math",
            source_sha256=sha256_file(
                Path(__file__).resolve().parents[1]
                / "coupled_retrieval/baselines/review_likelihood.cpp"
            ),
        ),
        ROOT / "evidence/compiled_likelihood_validation.json",
    )


def run(case, seed, nlive=1500):
    design = np.load(ROOT / "data/design.npz")
    row = int(np.flatnonzero(design["split"] == 2)[case])
    obs = np.r_[design["scalars"][row, :2], design["analytic"][row]]
    wave = np.geomspace(0.6, 5.3, 1000)
    response = bin_response_matrix(wave, EDGES[:-1], EDGES[1:])
    function = CompiledLikelihood(obs, wave, response, SIGMA)
    directory = ROOT / "runs" / f"reference_refined_case{case}_seed{seed}"
    directory.mkdir(exist_ok=True)
    if (directory / "metrics.json").exists():
        return
    start = time.perf_counter()
    # kappa_IR and gamma do not enter the isothermal analytic likelihood or
    # radius selection. Integrate them exactly and restore independent draws.
    sampler = dynesty.NestedSampler(
        function,
        prior_transform,
        11,
        nlive=nlive,
        sample=RSliceSampler(slices=10),
        bound="multi",
        rstate=np.random.default_rng(seed),
    )
    checkpoint = directory / "sampler.checkpoint"
    resume = checkpoint.exists()
    if resume:
        sampler = dynesty.NestedSampler.restore(str(checkpoint))
    sampler.run_nested(
        dlogz=0.08,
        print_progress=False,
        checkpoint_file=str(checkpoint),
        checkpoint_every=120,
        resume=resume,
    )
    results = sampler.results
    weights = np.exp(results.logwt - results.logz[-1])
    rng = np.random.default_rng(seed + 1)
    reduced = resample_equal(results.samples, weights, rstate=rng)
    full = rng.uniform(1e-7, 1 - 1e-7, (len(reduced), 13))
    full[:, :10] = reduced[:, :10]
    full[:, 12] = reduced[:, 10]
    np.savez_compressed(
        directory / "posterior.npz",
        unit=full,
        truth=design["unit"][row],
        reduced_samples=results.samples,
        weights=weights,
        logl=results.logl,
    )
    write_json_atomic(
        dict(
            case=case,
            seed=seed,
            nlive=nlive,
            effective_samples=float(1 / np.sum(weights**2)),
            logz=float(results.logz[-1]),
            logzerr=float(results.logzerr[-1]),
            ncall=int(np.sum(results.ncall)),
            seconds=time.perf_counter() - start,
            random_slices=10,
            numerically_sampled_dimensions=11,
            analytically_marginalized_coordinates=["kappa_ir", "gamma"],
            design_sha256=sha256_file(ROOT / "data/design.npz"),
            contract=(
                "Same selected prior and likelihood; two inactive "
                "coordinates integrated exactly; active nuisance remains free"
            ),
        ),
        directory / "metrics.json",
    )
    print("REFINED REFERENCE FINISHED", case, seed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3303)
    args = parser.parse_args()
    if args.validate:
        validate()
    else:
        run(args.case, args.seed)


if __name__ == "__main__":
    main()
