"""Native pRT follow-up experiments. Previous sealed results are read-only."""

# ruff: noqa: E402, E501
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("COUPLED_RESCUE_OUTPUT", str(REPO.parent / "presentation3_followup_2026-10-27")))
OLD = REPO.parent / "presentation3_results_2026-10-26"
if ROOT.resolve() == OLD.resolve():
    raise RuntimeError("Do not modify the sealed original study")
os.environ["COUPLED_REVIEW_OUTPUT"] = str(ROOT)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(REPO))

import numpy as np
import run_review_study as base

from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.petitradtrans_adapter import compute_tp_profile
from coupled_retrieval.data.rescue_model import (
    G_CGS,
    M_EARTH,
    R_EARTH,
    R_STAR,
    controlled_physics,
    passband_radius,
)
from coupled_retrieval.data.review_model import MOLAR_MASSES, accepted_prior, decode
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

PRESSURE = np.geomspace(1e-6, 100, 100)
RESPONSE = None
NATIVE_WAVE = None


def prepare():
    for name in ("data", "logs", "runs", "figures", "reports", "evidence", "source", "data/native_chunks"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    for dim in (2, 3):
        path = ROOT / "data" / f"control{dim}_unit.npz"
        if not path.exists():
            rng = np.random.default_rng(2026102700 + dim)
            unit = rng.uniform(1e-7, 1 - 1e-7, (14000, dim))
            split = np.r_[np.zeros(10000), np.ones(1500), np.full(1000, 2), np.full(1500, 3)].astype(np.uint8)
            np.savez_compressed(path, unit=unit, split=split)
    path = ROOT / "data/full_fresh_unit.npz"
    if not path.exists():
        np.savez_compressed(path, unit=accepted_prior(3000, 2026102712), split=np.r_[np.full(1000, 2), np.full(2000, 3)].astype(np.uint8))
    for dim, sizes in ((2, (129, 129)), (3, (33, 33, 17))):
        path = ROOT / "data" / f"grid{dim}_unit.npz"
        if not path.exists():
            axes = [np.linspace(0, 1, n) for n in sizes]
            unit = np.array(list(itertools.product(*axes)))
            np.savez_compressed(path, unit=unit, split=np.full(len(unit), 4, dtype=np.uint8), **{f"axis{j}": a for j, a in enumerate(axes)})
    paths = list((ROOT / "data").glob("*_unit.npz"))
    write_json_atomic(dict(inputs={p.name: sha256_file(p) for p in paths}, note="Native pRT is used for every dataset and grid node; final split 3 remains unopened until models are frozen."), ROOT / "evidence/input_designs.json")


def init_native():
    base.init_prt()


def native_spectrum(physical, row=0, reference_pressure=10.0, reference_radius=None, temperatures=None):
    global RESPONSE, NATIVE_WAVE
    p = physical
    fractions = p["vmr"][row] * MOLAR_MASSES / p["mu"][row]
    if abs(fractions.sum() - 1) > 1e-12:
        raise ValueError("Mass fractions do not close")
    abundances = {name: np.full(100, x) for name, x in zip(["H2", "He", *base.LINES, "N2"], fractions, strict=True)}
    tp = compute_tp_profile(p["teq"][row], p["kappa"][row], p["gamma"][row], PRESSURE, p["gravity"][row], 100.0) if temperatures is None else temperatures
    radius = p["radius"][row] * R_EARTH if reference_radius is None else reference_radius
    gravity = G_CGS * p["mass"][row] * M_EARTH / radius**2
    wave, radii, _ = base.RT.calculate_transit_radii(
        temperatures=tp, mass_fractions=abundances,
        mean_molar_masses=np.full(100, p["mu"][row]), reference_gravity=gravity,
        reference_pressure=reference_pressure, planet_radius=radius,
        opaque_cloud_top_pressure=p["cloud"][row], variable_gravity=True,
    )
    order = np.argsort(wave)
    wave = np.asarray(wave)[order] * 1e4
    if RESPONSE is None:
        NATIVE_WAVE = wave
        RESPONSE = bin_response_matrix(wave, base.EDGES[:-1], base.EDGES[1:])
    np.testing.assert_array_equal(wave, NATIVE_WAVE)
    depth = RESPONSE @ (1e6 * (np.asarray(radii)[order] / R_STAR) ** 2)
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise FloatingPointError("Invalid pRT spectrum")
    return depth, tp


def generate_chunk(job):
    name, start, unit = job
    path = ROOT / "data/native_chunks" / f"{name}_{start:06d}.npz"
    digest = hashlib.sha256(unit.tobytes()).hexdigest()
    record = path.with_suffix(".json")
    if path.exists() and record.exists():
        meta = json.loads(record.read_text())
        if meta["input_digest"] != digest or meta["failures"]:
            raise ValueError(f"Invalid saved chunk: {path}")
        return name, start, len(unit)
    p = decode(unit) if name == "full_fresh" else controlled_physics(unit)
    depths = np.full((len(unit), 100), np.nan)
    tmin, tmax = np.full(len(unit), np.nan), np.full(len(unit), np.nan)
    failures = []
    started = time.perf_counter()
    for i in range(len(unit)):
        try:
            depths[i], tp = native_spectrum(p, i)
            tmin[i], tmax[i] = tp.min(), tp.max()
        except Exception as error:
            failures.append(dict(row=start + i, error=repr(error)))
    np.savez_compressed(path, depth=depths, temperature_min=tmin, temperature_max=tmax, mu=p["mu"])
    write_json_atomic(dict(name=name, start=start, rows=len(unit), input_digest=digest, failures=failures, seconds=time.perf_counter() - started), record)
    if failures:
        raise RuntimeError(f"Native pRT failures recorded in {record}")
    return name, start, len(unit)


def assemble(name):
    unit_data = np.load(ROOT / "data" / f"{name}_unit.npz")
    unit, split = unit_data["unit"], unit_data["split"]
    files = sorted((ROOT / "data/native_chunks").glob(f"{name}_*.npz"))
    arrays = {k: np.concatenate([np.load(f)[k] for f in files]) for k in ("depth", "temperature_min", "temperature_max", "mu")}
    if arrays["depth"].shape != (len(unit), 100) or not np.isfinite(arrays["depth"]).all():
        raise ValueError("Incomplete or nonfinite dataset")
    rng = np.random.default_rng(2026102800 + (12 if name == "full_fresh" else int(name[-1])))
    payload = dict(unit=unit, split=split, **arrays)
    if not name.startswith("grid"):
        payload["observed"] = arrays["depth"] + rng.normal(size=arrays["depth"].shape) * base.SIGMA
        p = decode(unit) if name == "full_fresh" else controlled_physics(unit)
        payload["radius_band"] = passband_radius(arrays["depth"], base.EDGES)
        if name == "full_fresh":
            payload["scalars"] = np.column_stack((p["mass"] * (1 + .05 * rng.normal(size=len(unit))), p["radius"] * (1 + .02 * rng.normal(size=len(unit))), np.full(len(unit), np.log(.05)), np.full(len(unit), np.log(.02))))
        else:
            payload["scalars"] = np.zeros((len(unit), 4))
    else:
        payload.update({k: unit_data[k] for k in unit_data.files if k.startswith("axis")})
    path = ROOT / "data" / f"{name}.npz"
    np.savez_compressed(path, **payload)
    write_json_atomic(dict(name=name, rows=len(unit), finite_rows=int(np.isfinite(arrays["depth"]).all(1).sum()), cold_cia_rows=int((arrays["temperature_min"] < 200).sum()), minimum_temperature=float(arrays["temperature_min"].min()), maximum_temperature=float(arrays["temperature_max"].max()), data_sha256=sha256_file(path), native=True), path.with_suffix(".json"))
    print("DATASET_COMPLETE", name, len(unit), flush=True)


def configure_native():
    from petitRADTRANS.config import petitradtrans_config_parser as config
    config_dir = ROOT / "data/prt_config"
    config_dir.mkdir(exist_ok=True)
    type(config)._directory = str(config_dir)
    type(config)._config_file = str(config_dir / "petitradtrans_config_file.ini")
    config._directory = str(config_dir)
    config._config_file = type(config)._config_file
    config.save()
    config.set_input_data_path(str(base.OPACITIES))
    config.save()


def generate(workers=8):
    prepare()
    configure_native()
    names = ("control2", "full_fresh", "control3", "grid2", "grid3")
    inputs = {name: np.load(ROOT / "data" / f"{name}_unit.npz")["unit"] for name in names}
    jobs = [(name, start, unit[start:start + 100]) for name, unit in inputs.items() for start in range(0, len(unit), 100)]
    pending = {name: int(np.ceil(len(unit) / 100)) for name, unit in inputs.items()}
    assembled = set()
    elapsed = time.perf_counter()
    done = {name: 0 for name in names}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_native) as pool:
        futures = [pool.submit(generate_chunk, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            name, start, count = future.result()
            done[name] += count
            pending[name] -= 1
            status = dict(completed=done, total={n: len(u) for n, u in inputs.items()}, elapsed_seconds=time.perf_counter() - elapsed, workers=workers)
            write_json_atomic(status, ROOT / "evidence/generation_status.json")
            print("CHUNK", name, start, count, "total", sum(done.values()), flush=True)
            if pending[name] == 0 and name not in assembled:
                assemble(name)
                assembled.add(name)
    write_json_atomic(dict(status="complete", workers=workers, seconds=time.perf_counter() - elapsed, rows=sum(done.values()), opacity_files={str(p): sha256_file(p) for p in base.OPACITIES.rglob("*.h5")}), ROOT / "evidence/native_generation.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "generate"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        generate(args.workers)


if __name__ == "__main__":
    main()
