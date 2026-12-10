"""Native-spectrum real-data compatibility pilot, not a neural retrieval claim."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('COUPLED_REAL_OUTPUT', str(REPO.parent / 'work/real_case')))
SEALED = Path(os.environ.get('COUPLED_SEALED_FOLLOWUP', str(REPO.parent / 'results/course/03_controlled_followup')))
os.environ['COUPLED_REVIEW_OUTPUT'] = str(ROOT)
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import run_review_study as native
from coupled_retrieval.data.instrument import bin_response_matrix
from coupled_retrieval.data.petitradtrans_adapter import compute_tp_profile
from coupled_retrieval.data.public_data import load_cds_fig4
from coupled_retrieval.data.real_case import (
    envelope_for_radius, gas_composition, interior_radius, profile_offsets, split_residual,
)
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

PARAMETERS = ['R10_earth', 'Teq_parameter_K', 'log10_H2O_over_H2He',
              'log10_CO2_over_H2He', 'log10_CH4_over_H2He', 'log10_cloud_bar', 'mass_earth']
LOWER = np.array([1.8, 260., -6., -8., -8., -6., 3.])
UPPER = np.array([2.8, 800., -.305, -.305, -.305, 2., 14.])
PRESSURE = np.geomspace(1e-6, 100, 100)
EARTH_RADIUS, EARTH_MASS, SOLAR_RADIUS, GRAVITY = 6.371e8, 5.9722e27, 6.957e10, 6.67430e-8
FRAME = RESPONSE = NATIVE_WAVE = None


def prepare():
    for name in ('data', 'runs', 'logs', 'reports', 'figures', 'evidence', 'source'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    source = SEALED / 'evidence/previous_review/inputs/k218b_jwst_fig4.dat'
    destination = ROOT / 'data/k218b_jwst_fig4.dat'
    expected = 'd4d8d24a58e7736440b3edc2e4870d108a292d4d0843a94ce8627db23546cd56'
    if sha256_file(source) != expected:
        raise ValueError('Archived public data do not match the pinned source digest')
    if destination.exists() and sha256_file(destination) != expected:
        raise ValueError('New case-study data were modified')
    shutil.copy2(source, destination)
    frame = load_cds_fig4(destination)
    frame.to_csv(ROOT / 'data/observations.csv', index=False)
    config_dir = ROOT / 'data/prt_config'
    config_dir.mkdir(exist_ok=True)
    from petitRADTRANS.config import petitradtrans_config_parser as config
    type(config)._directory = str(config_dir)
    type(config)._config_file = str(config_dir / 'petitradtrans_config_file.ini')
    config._directory, config._config_file = str(config_dir), type(config)._config_file
    config.save()
    config.set_input_data_path(str(native.OPACITIES))
    config.save()
    write_json_atomic(dict(
        data_sha256=expected, bins=len(frame),
        instruments=frame.groupby('instrument').size().to_dict(),
        source_url='https://cdsarc.cds.unistra.fr/ftp/J/AJ/170/257/fig4.dat',
        article='https://doi.org/10.3847/1538-3881/ae0338',
        mass_measurement=dict(value=8.63, sigma=1.35, units='Earth masses'),
        stellar_radius_solar=.4445,
        system_properties_source='https://arxiv.org/html/2501.18477v2#S4.T3',
        likelihood='Two-piece quadratic approximation to asymmetric quoted depth uncertainties; independent bins; profiled NRS1/NRS2 offsets with 50 ppm Gaussian penalties.',
        measured_broadband_radius_used_as_independent_likelihood=False,
        reason='Transit radius is encoded in the absolute spectrum. Do not double count it as a pressure-10-bar radius or an independent same-data constraint.',
        neural_deployment='BLOCKED: saved training masses 1-8 Earth masses, fixed star/noise/layout, full-model calibration rule failed.',
        original_archives_read_only=True,
        scientific_scope='Exploratory joint-forward-model compatibility and sensitivity fits, not posterior intervals, significance, or physical interior measurements.',
    ), ROOT / 'evidence/input_provenance.json')
    for source_file in (Path(__file__), REPO / 'coupled_retrieval/data/real_case.py',
                        REPO / 'coupled_retrieval/data/instrument.py',
                        REPO / 'coupled_retrieval/data/petitradtrans_adapter.py',
                        REPO / 'coupled_retrieval/data/review_model.py'):
        shutil.copy2(source_file, ROOT / 'source' / source_file.name)
    write_json_atomic({p.name: sha256_file(p) for p in (ROOT / 'source').glob('*.py')},
                      ROOT / 'evidence/source_hashes.json')


def initialize():
    global FRAME
    FRAME = load_cds_fig4(ROOT / 'data/k218b_jwst_fig4.dat')
    native.init_prt()


def spectrum(theta, setting):
    """pRT native wavelengths integrated directly into all 167 observed bins."""
    global RESPONSE, NATIVE_WAVE
    radius, teq, water, co2, ch4, cloud, mass = theta
    vmr, fractions, mu = gas_composition([water, co2, ch4])
    gravity = GRAVITY * mass * EARTH_MASS / (radius * EARTH_RADIUS)**2
    temperatures = compute_tp_profile(teq, .01, setting.get('gamma', .4), PRESSURE, gravity, 100.)
    hydro = native.RT._compute_radius_hydrostatic_equilibrium(
        PRESSURE, temperatures, np.full(100, mu), gravity, 10., radius * EARTH_RADIUS, True)
    if not np.isfinite(hydro).all() or np.any(hydro <= 0) or hydro.max() > 2 * radius * EARTH_RADIUS or temperatures.min() < 200:
        raise ValueError('Outside compact hydrostatic/CIA domain')
    abundance = {key: np.full(100, value) for key, value in zip(
        ['H2', 'He', *native.LINES, 'N2'], fractions, strict=True)}
    waves, radii, _ = native.RT.calculate_transit_radii(
        temperatures=temperatures, mass_fractions=abundance,
        mean_molar_masses=np.full(100, mu), reference_gravity=gravity,
        reference_pressure=10., planet_radius=radius * EARTH_RADIUS,
        opaque_cloud_top_pressure=10**cloud, variable_gravity=True)
    order = np.argsort(waves)
    wave = np.asarray(waves)[order] * 1e4
    if RESPONSE is None:
        half = FRAME['wavelength_half_width_um'].to_numpy()
        centers = FRAME['wavelength_um'].to_numpy()
        RESPONSE = bin_response_matrix(wave, centers - half, centers + half)
        NATIVE_WAVE = wave
    np.testing.assert_array_equal(wave, NATIVE_WAVE)
    depth = RESPONSE @ (1e6 * (np.asarray(radii)[order] / (setting.get('star', .4445) * SOLAR_RADIUS))**2)
    if not np.isfinite(depth).all() or np.any(depth <= 0) or np.any(depth >= 1e6):
        raise ValueError('Nonphysical transit depth')
    return depth, dict(vmr=vmr.tolist(), mu=mu, temperature_min=float(temperatures.min()),
                       temperature_max=float(temperatures.max()), max_radius_ratio=float(hydro.max() / (radius * EARTH_RADIUS)))


def observations(setting):
    instrument = FRAME['instrument'].to_numpy(dtype=str)
    active = np.ones(len(FRAME), dtype=bool)
    if setting.get('subset') == 'niriss':
        active = np.isin(instrument, ['O1', 'O2'])
    elif setting.get('subset') == 'nirspec':
        active = np.isin(instrument, ['NRS1', 'NRS2'])
    return (FRAME['depth_ppm'].to_numpy(), FRAME['uncertainty_minus_ppm'].to_numpy(),
            FRAME['uncertainty_plus_ppm'].to_numpy(), instrument, active)


def fit(job):
    name, initial, setting, limit = job
    directory = ROOT / 'runs' / name
    directory.mkdir(exist_ok=True)
    if (directory / 'result.json').exists():
        return json.loads((directory / 'result.json').read_text())
    obs, minus, plus, inst, active = observations(setting)
    free = np.arange(7) if 'mass_fixed' not in setting else np.arange(6)
    initial = np.asarray(initial, dtype=float).copy()
    if 'mass_fixed' in setting:
        initial[6] = setting['mass_fixed']
    history, failures = [], []
    best_value, best_theta = float('inf'), None
    started = time.perf_counter()
    def residual(values):
        nonlocal best_value, best_theta
        theta = initial.copy()
        theta[free] = values
        try:
            depth, _ = spectrum(theta, setting)
            predicted, offsets = profile_offsets(depth, obs, minus, plus, inst, active,
                                                enabled=setting.get('offsets', True))
            result = np.r_[split_residual(predicted, obs, minus, plus)[active],
                           offsets / 50., (theta[6] - 8.63) / 1.35 if 'mass_fixed' not in setting else 0.]
            cost = float(result @ result)
            history.append([*theta, cost])
            if cost < best_value:
                best_value, best_theta = cost, theta.copy()
            if len(history) % 25 == 0:
                print(name, 'calls', len(history), 'best_objective', round(best_value, 3), flush=True)
            return result
        except (ValueError, FloatingPointError) as error:
            failures.append(dict(theta=theta.tolist(), error=repr(error)))
            return np.full(int(active.sum()) + 3, 1e5)
    result = least_squares(residual, initial[free], bounds=(LOWER[free], UPPER[free]),
                           diff_step=1e-3, x_scale='jac', ftol=1e-5, xtol=1e-5, gtol=1e-3,
                           max_nfev=limit)
    if best_theta is None:
        raise RuntimeError(f'No valid physical calls in {name}')
    theta = best_theta
    depth, physics = spectrum(theta, setting)
    predicted, offsets = profile_offsets(depth, obs, minus, plus, inst, active,
                                        enabled=setting.get('offsets', True))
    spectral_residual = split_residual(predicted, obs, minus, plus)
    record = dict(name=name, setting=setting, parameters=dict(zip(PARAMETERS, theta.tolist(), strict=True)),
                  physics=physics, offsets_ppm=offsets.tolist(), objective=best_value,
                  active_bins=int(active.sum()), spectral_chi2=float(np.sum(spectral_residual[active]**2)),
                  chi2_per_bin=float(np.mean(spectral_residual[active]**2)),
                  rms_ppm=float(np.sqrt(np.mean((predicted[active] - obs[active])**2))),
                  calls=len(history), invalid_calls=len(failures), optimizer_success=bool(result.success),
                  optimizer_status=int(result.status), optimizer_message=str(result.message),
                  scipy_nfev=int(result.nfev), optimality=float(result.optimality),
                  seconds=time.perf_counter() - started,
                  log10_H2O_VMR=float(np.log10(physics['vmr'][2])),
                  log10_CO2_VMR=float(np.log10(physics['vmr'][3])),
                  log10_CH4_VMR=float(np.log10(physics['vmr'][4])),
                  boundary_parameters=[PARAMETERS[j] for j in free if min((theta[j] - LOWER[j]) / (UPPER[j] - LOWER[j]), (UPPER[j] - theta[j]) / (UPPER[j] - LOWER[j])) < .01],
                  interpretation='Local profiled fit; no posterior, uncertainty interval, evidence, or detection significance.')
    np.savez_compressed(directory / 'fit_arrays.npz', theta=theta, physical_depth=depth,
                        adjusted_depth=predicted, residual=spectral_residual, active=active,
                        history=np.asarray(history))
    write_json_atomic(dict(failures=failures), directory / 'invalid_calls.json')
    write_json_atomic(record, directory / 'result.json')
    print('FIT_COMPLETE', name, 'chi2/bin', record['chi2_per_bin'], 'calls', len(history), flush=True)
    return record


def execute(workers=4, limit=35):
    prepare()
    started = time.perf_counter()
    seeds = [[2.45, 320., -4., -2., -2., -1., 8.63],
             [2.4, 450., -5., -4., -1.2, -2., 8.63],
             [2.5, 600., -3., -2., -3., 0., 8.63]]
    context = multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                               initializer=initialize) as pool:
        jobs = [(f'baseline_start{j}', seed, {}, limit) for j, seed in enumerate(seeds)]
        baseline = list(pool.map(fit, jobs))
        best = min(baseline, key=lambda x: x['objective'])
        start = [best['parameters'][p] for p in PARAMETERS]
        settings = [('no_offsets', {'offsets': False}),
                    ('mass_minus_sigma', {'mass_fixed': 7.28}),
                    ('mass_plus_sigma', {'mass_fixed': 9.98}),
                    ('gamma_low', {'gamma': .1}), ('gamma_high', {'gamma': 1.2}),
                    ('stellar_radius_alternative', {'star': .41}),
                    ('niriss_only', {'subset': 'niriss'}),
                    ('nirspec_only', {'subset': 'nirspec'})]
        jobs = []
        for name, setting in settings:
            initial = start.copy()
            if name.startswith('gamma'):
                initial[1] = max(initial[1], 350.)
            jobs.append((name, initial, setting, limit))
        sensitivity = list(pool.map(fit, jobs))
    write_json_atomic(dict(status='fits_complete', baseline_best=best['name'],
                           fits=len(baseline) + len(sensitivity), workers=workers,
                           wall_seconds=time.perf_counter() - started,
                           scientific_scope='Profile-fit compatibility pilot, not validated retrieval'),
                      ROOT / 'evidence/run_status.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run', 'smoke'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-nfev', type=int, default=35)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'smoke':
        prepare()
        initialize()
        start = time.perf_counter()
        depth, physics = spectrum([2.45, 350, -4, -2, -2, -1, 8.63], {})
        print(json.dumps(dict(seconds=time.perf_counter() - start, bins=len(depth),
                              depth_range=[float(depth.min()), float(depth.max())], physics=physics)))
    else:
        execute(args.workers, args.max_nfev)


if __name__ == '__main__':
    main()
