"""Build a transparent report from completed K2-18 b native fit artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import k218_real_case as case
from coupled_retrieval.data.real_case import (
    envelope_for_radius, interior_radius, profile_offsets, split_residual,
)
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT = case.ROOT
COLORS = ['#176596', '#B65D20', '#277455', '#7850A0']
MARKERS = ['o', 's', '^', 'D']


def load_frame(record):
    source = record['setting'].get('data_source', 'CDS')
    return pd.read_csv(ROOT / ('data/observations.csv' if source == 'CDS' else f'data/{source}_observations.csv'))


def flat_fit(frame, setting):
    obs = frame['depth_ppm'].to_numpy()
    minus, plus = frame['uncertainty_minus_ppm'].to_numpy(), frame['uncertainty_plus_ppm'].to_numpy()
    inst = frame['instrument'].to_numpy(dtype=str)
    active = np.ones(len(obs), dtype=bool)
    def residual(value):
        predicted, offsets = profile_offsets(np.full(len(obs), value[0]), obs, minus, plus, inst, active,
                                            enabled=setting.get('offsets', True))
        return np.r_[split_residual(predicted, obs, minus, plus), offsets / 50.]
    fit = least_squares(residual, [np.median(obs)], bounds=([0.], [1e6]),
                        ftol=1e-12, xtol=1e-12, gtol=1e-10)
    predicted, offsets = profile_offsets(np.full(len(obs), fit.x[0]), obs, minus, plus, inst, active,
                                        enabled=setting.get('offsets', True))
    chi = float(np.sum(split_residual(predicted, obs, minus, plus)**2))
    return dict(level_ppm=float(fit.x[0]), chi2=chi, chi2_per_bin=chi / len(obs),
                offsets_ppm=offsets.tolist(), objective=float(np.sum(residual(fit.x)**2)))


def audit(records):
    expected = {f'baseline_start{j}' for j in range(3)} | {
        'no_offsets', 'mass_minus_sigma', 'mass_plus_sigma', 'gamma_low', 'gamma_high',
        'stellar_radius_alternative', 'niriss_only', 'nirspec_only',
        'exploratory_cloud_start_minus4', 'exploratory_cloud_start_minus5',
        'FIREFLy_start0', 'FIREFLy_start1', 'exoTEDRF_start0', 'exoTEDRF_start1'}
    if {r['name'] for r in records} != expected:
        raise ValueError('Expected 17 completed run records; refuse partial delivery')
    for record in records:
        a = np.load(ROOT / 'runs' / record['name'] / 'fit_arrays.npz')
        frame = load_frame(record)
        assert len(a['physical_depth']) == len(frame)
        assert np.isfinite(a['physical_depth']).all() and np.isfinite(a['history']).all()
        obs = frame['depth_ppm'].to_numpy()
        minus, plus = frame['uncertainty_minus_ppm'].to_numpy(), frame['uncertainty_plus_ppm'].to_numpy()
        predicted, offsets = profile_offsets(a['physical_depth'], obs, minus, plus,
                                            frame['instrument'].to_numpy(dtype=str), a['active'],
                                            enabled=record['setting'].get('offsets', True))
        residual = split_residual(predicted, obs, minus, plus)
        np.testing.assert_allclose(predicted, a['adjusted_depth'], atol=1e-8)
        np.testing.assert_allclose(residual, a['residual'], atol=1e-8)
        chi = float(np.sum(residual[a['active']]**2))
        penalty = float(np.sum((offsets / 50.)**2))
        if 'mass_fixed' not in record['setting']:
            penalty += ((record['parameters']['mass_earth'] - 8.63) / 1.35)**2
        np.testing.assert_allclose(chi, record['spectral_chi2'], rtol=1e-10)
        np.testing.assert_allclose(chi + penalty, record['objective'], rtol=1e-10)
        np.testing.assert_allclose(a['history'][:, -1].min(), record['objective'], rtol=1e-10)
        assert record['physics']['temperature_min'] >= 200
        assert record['physics']['max_radius_ratio'] <= 2
        assert abs(sum(record['physics']['vmr']) - 1) < 1e-12
    for name, digest in json.loads((ROOT / 'evidence/source_hashes.json').read_text()).items():
        assert sha256_file(ROOT / 'source' / name) == digest
    for entry in json.loads((ROOT / 'evidence/independent_data_provenance.json').read_text())['files']:
        assert sha256_file(ROOT / entry['local']) == entry['sha256']
    assert sha256_file(ROOT / 'data/k218b_jwst_fig4.dat') == 'd4d8d24a58e7736440b3edc2e4870d108a292d4d0843a94ce8627db23546cd56'
    return dict(status='passed', completed_runs=len(records),
                native_fit_calls=sum(r['calls'] for r in records),
                invalid_attempts=sum(r['invalid_calls'] for r in records),
                scipy_successes=sum(r['optimizer_success'] for r in records),
                checks=['raw data hashes', 'frozen numerical source snapshots', 'array shape and finiteness',
                        'independent recomputation of offsets, residuals and objectives',
                        'minimum recorded objective matches chosen fit', 'compact-domain checks', 'gas closure'],
                neural_posterior_claim=False)


def save_figure(figure, name, pdf):
    figure.savefig(ROOT / f'figures/{name}.pdf', bbox_inches='tight')
    figure.savefig(ROOT / f'figures/{name}.png', dpi=220, bbox_inches='tight')
    pdf.savefig(figure, bbox_inches='tight')
    plt.close(figure)


def plot_spectrum(record, ax, residual_ax=None):
    frame = load_frame(record)
    a = np.load(ROOT / 'runs' / record['name'] / 'fit_arrays.npz')
    for j, inst in enumerate(['O1', 'O2', 'NRS1', 'NRS2']):
        selected = frame['instrument'].to_numpy(dtype=str) == inst
        x = frame.loc[selected, 'wavelength_um'].to_numpy()
        y = frame.loc[selected, 'depth_ppm'].to_numpy()
        err = frame.loc[selected, ['uncertainty_minus_ppm', 'uncertainty_plus_ppm']].to_numpy().T
        ax.errorbar(x, y, yerr=err, fmt=MARKERS[j], ms=3, lw=.65,
                    color=COLORS[j], alpha=.8, label=inst)
        order = np.argsort(x)
        ax.plot(x[order], a['adjusted_depth'][selected][order], color='#222222', lw=1.25)
        if residual_ax is not None:
            residual_ax.scatter(x, a['residual'][selected], marker=MARKERS[j], s=13, color=COLORS[j])
    ax.set_ylabel('Transit depth (ppm)')
    ax.set_xlim(.58, 5.3)
    if residual_ax is not None:
        residual_ax.axhline(0, color='#333333', lw=.7)
        residual_ax.axhline(2, color='#999999', lw=.6, ls='--')
        residual_ax.axhline(-2, color='#999999', lw=.6, ls='--')
        residual_ax.set_ylabel('Residual / error')
        residual_ax.set_xlabel('Wavelength (micrometres)')
        residual_ax.set_xlim(.58, 5.3)
    else:
        ax.set_xlabel('Wavelength (micrometres)')


def build():
    records = [json.loads(p.read_text()) for p in sorted((ROOT / 'runs').glob('*/result.json'))]
    checked = audit(records)
    by_name = {r['name']: r for r in records}
    primary = min([by_name[f'baseline_start{j}'] for j in range(3)], key=lambda x: x['objective'])
    best_reductions = [min([by_name[f'{pipeline}_start{j}'] for j in range(2)], key=lambda x: x['objective'])
                       for pipeline in ('FIREFLy', 'exoTEDRF')]
    compact = []
    for r in records:
        compact.append(dict(name=r['name'], source=r['setting'].get('data_source', 'CDS'),
                            active_bins=r['active_bins'], objective=r['objective'],
                            chi2_per_bin=r['chi2_per_bin'], rms_ppm=r['rms_ppm'],
                            log10_H2O_VMR=r['log10_H2O_VMR'], log10_CO2_VMR=r['log10_CO2_VMR'],
                            log10_CH4_VMR=r['log10_CH4_VMR'], **r['parameters'],
                            offset_NRS1_ppm=r['offsets_ppm'][0], offset_NRS2_ppm=r['offsets_ppm'][1],
                            optimizer_success=r['optimizer_success'], calls=r['calls'],
                            boundary_parameters=', '.join(r['boundary_parameters'])))
    table = pd.DataFrame(compact)
    table.to_csv(ROOT / 'reports/fit_summary.csv', index=False)
    flat = {r['name']: flat_fit(load_frame(r), r['setting']) for r in [primary, *best_reductions]}
    write_json_atomic(flat, ROOT / 'reports/flat_spectrum_comparisons.json')
    interior = []
    p = primary['parameters']
    for water in [0., .25, .5, .75, .95]:
        solid = np.array([(1 - water) / 3, 2 * (1 - water) / 3, water])
        for age in [1., 5., 10.]:
            hhe = envelope_for_radius(p['R10_earth'], p['mass_earth'], solid, p['Teq_parameter_K'], age)
            recovered = interior_radius(p['mass_earth'], solid, hhe, p['Teq_parameter_K'], age) if hhe is not None else np.nan
            interior.append(dict(solid_water_fraction=water, age_gyr=age, compatible=hhe is not None,
                                 f_hhe=hhe, f_iron=solid[0] * (1 - hhe) if hhe is not None else np.nan,
                                 f_rock=solid[1] * (1 - hhe) if hhe is not None else np.nan,
                                 f_water=water * (1 - hhe) if hhe is not None else np.nan,
                                 R10_target=p['R10_earth'], R10_recovered=recovered,
                                 mass_earth=p['mass_earth'], Teq_parameter_K=p['Teq_parameter_K']))
    interiors = pd.DataFrame(interior)
    interiors.to_csv(ROOT / 'reports/compatible_interior_examples.csv', index=False)
    recovered = interiors.loc[interiors['compatible']]
    assert np.max(np.abs(recovered['R10_recovered'] - recovered['R10_target'])) < 1e-9
    comparisons = []
    for r in [primary, *best_reductions]:
        comparisons.append(dict(run=r['name'], log10_CH4_VMR=r['log10_CH4_VMR'],
                                difference_from_Madhusudhan2023_median_dex=r['log10_CH4_VMR'] + 1.74,
                                inside_Schmidt2025_reported_1sigma_range=(-2.14 <= r['log10_CH4_VMR'] <= -.53),
                                interpretation='Point fit versus published posterior summary; unmatched physical assumptions and data treatments; not accuracy or statistical tension'))
    pd.DataFrame(comparisons).to_csv(ROOT / 'reports/literature_context.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    with PdfPages(ROOT / 'K2_18b_Real_Case_Figures.pdf', metadata={'Author': 'Roddur Das, 2211091',
                  'Title': 'K2-18 b real-data joint-model compatibility study'}) as pdf:
        fig, axes = plt.subplots(2, 1, figsize=(10.5, 7), sharex=True,
                                 gridspec_kw={'height_ratios': [2.4, 1]}, layout='constrained')
        plot_spectrum(primary, axes[0], axes[1])
        axes[0].set_title(f'K2-18 b: native-bin fit to 167 public measurements\n'
                          f'CDS spectrum | spectral chi2 / N = {primary["chi2_per_bin"]:.3f} | local profiled fit')
        axes[0].legend(ncol=4, loc='upper left', frameon=False)
        axes[0].text(.99, .02, 'Black: fitted model, including profiled instrument offsets',
                     transform=axes[0].transAxes, ha='right', fontsize=8)
        save_figure(fig, '01_observed_spectrum_and_fit', pdf)

        sensitivity_names = [primary['name'], 'no_offsets', 'mass_minus_sigma', 'mass_plus_sigma',
                             'gamma_low', 'gamma_high', 'stellar_radius_alternative',
                             'niriss_only', 'nirspec_only', 'exploratory_cloud_start_minus4',
                             'exploratory_cloud_start_minus5']
        labels = ['Baseline', 'No offsets', 'Mass 7.28', 'Mass 9.98', 'Gamma 0.1', 'Gamma 1.2',
                  'Stellar radius 0.41', 'NIRISS only', 'NIRSpec only', 'Cloud start -4', 'Cloud start -5']
        fig, axes = plt.subplots(1, 3, figsize=(11, 6), sharey=True, layout='constrained')
        for ax, key, title in zip(axes, ['log10_CH4_VMR', 'log10_CO2_VMR', 'log10_H2O_VMR'],
                                  ['Methane', 'Carbon dioxide', 'Water'], strict=True):
            values = [by_name[name][key] for name in sensitivity_names]
            ax.axvline(values[0], color='#777777', lw=.8, ls='--')
            for j, value in enumerate(values):
                marker = 'x' if not by_name[sensitivity_names[j]]['optimizer_success'] else ('D' if j == 0 else 'o')
                ax.scatter(value, j, marker=marker, s=42,
                           color=COLORS[0] if j < 7 else COLORS[1], zorder=3)
            ax.set_title(title)
            ax.set_xlabel('log10 volume mixing ratio')
            ax.grid(axis='x', alpha=.18)
        axes[0].set_yticks(np.arange(len(labels)), labels)
        axes[0].invert_yaxis()
        fig.suptitle('Assumption sensitivity: point fits, not uncertainty intervals\n'
                     'Cross marker: iteration budget reached without solver convergence', fontsize=12)
        save_figure(fig, '02_assumption_sensitivity', pdf)

        fig, axes = plt.subplots(3, 1, figsize=(10.5, 10), sharex=True, layout='constrained')
        for ax, r, title in zip(axes, [primary, *best_reductions], ['CDS Figure 4', 'FIREFLy R100', 'exoTEDRF R100'], strict=True):
            plot_spectrum(r, ax)
            ax.set_title(f'{title}: N={r["active_bins"]}, spectral chi2 / N={r["chi2_per_bin"]:.3f}')
            ax.legend(ncol=4, loc='upper left', frameon=False, fontsize=8)
        fig.suptitle('Three data products from the same transits, fitted separately')
        save_figure(fig, '03_reduction_comparison', pdf)

        fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
        ax.errorbar(-1.74, 0, xerr=[[.69], [.59]], fmt='s', color='#333333', capsize=4,
                    label='Published posterior summary')
        ax.plot([-2.14, -.53], [1, 1], color='#777777', lw=3)
        ax.plot([-2.14, -.53], [1, 1], '|', color='#333333', ms=12)
        for j, r in enumerate([primary, *best_reductions]):
            ax.scatter(r['log10_CH4_VMR'], j + 2, color=COLORS[j], marker=MARKERS[j], s=65)
        ax.set_yticks(range(5), ['Madhusudhan 2023: median and 68% interval',
                                'Schmidt 2025: reported 1-sigma range',
                                'Our CDS local fit', 'Our FIREFLy local fit', 'Our exoTEDRF local fit'])
        ax.invert_yaxis()
        ax.set_xlabel('log10 methane volume mixing ratio')
        ax.set_title('Published constraints and our point fits\nDifferent models and data treatments; agreement is not validation')
        ax.grid(axis='x', alpha=.2)
        save_figure(fig, '04_published_methane_context', pdf)

        fig, ax = plt.subplots(figsize=(9.5, 6), layout='constrained')
        for j, age in enumerate([1., 5., 10.]):
            sub = recovered.loc[recovered['age_gyr'] == age]
            ax.scatter(100 * sub['f_water'], 100 * sub['f_hhe'], marker=MARKERS[j], s=65,
                       color=COLORS[j], label=f'Age {age:g} Gyr; dry iron:rock = 1:2')
        ax.set_xlabel('Interior water mass fraction (%)')
        ax.set_ylabel('H/He envelope mass fraction (%)')
        ax.set_title('Different interiors reproduce the same fitted 10-bar radius\n'
                     f'R10={p["R10_earth"]:.3f} Earth radii, mass={p["mass_earth"]:.2f} Earth masses')
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
        ax.text(.02, .03, 'Compatible examples in the surrogate model, not a posterior\n'
                          'Atmospheric water is not tied to interior water inventory',
                transform=ax.transAxes, ha='left', fontsize=9)
        save_figure(fig, '05_interior_nonuniqueness', pdf)

        fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
        for j, name in enumerate([f'baseline_start{k}' for k in range(3)] +
                                  ['exploratory_cloud_start_minus4', 'exploratory_cloud_start_minus5']):
            history = np.load(ROOT / 'runs' / name / 'fit_arrays.npz')['history'][:, -1]
            ax.plot(np.arange(1, len(history) + 1), np.minimum.accumulate(history),
                    lw=1.3, ls=['-', '--', ':', '-.', '-'][j], label=name)
        ax.set_xlabel('Valid native forward-model calls, including finite differences')
        ax.set_ylabel('Best penalized chi2 reached')
        ax.set_title('Local-search initialization check: no global-optimum claim')
        ax.set_yscale('log')
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.18)
        save_figure(fig, '06_optimization_traces', pdf)

    row_text = '\n'.join(f'| {r["name"]} | {r["active_bins"]} | {r["chi2_per_bin"]:.3f} | '
                          f'{r["log10_CH4_VMR"]:.3f} | {r["log10_CO2_VMR"]:.3f} | '
                          f'{r["log10_H2O_VMR"]:.3f} | {r["optimizer_success"]} | '
                          f'{", ".join(r["boundary_parameters"]) or "none"} |' for r in records)
    reference_text = '\n'.join(f'- {r["name"]}: CH4 log10 VMR {r["log10_CH4_VMR"]:.3f}, '
                                f'difference from the 2023 published median {r["log10_CH4_VMR"] + 1.74:+.3f} dex. '
                                f'Flat-spectrum chi2/N {flat[r["name"]]["chi2_per_bin"]:.3f}; '
                                f'physical-fit chi2/N {r["chi2_per_bin"]:.3f}.' for r in [primary, *best_reductions])
    report = f'''# K2-18 b real-data joint-model compatibility study

Roddur Das, 2211091. Machine Learning course project. 29 October 2026.

## Main conclusion

The project's native atmospheric forward model can fit a real K2-18 b spectrum
at its actual finite bin locations. The primary CDS fit has spectral chi2/N
{primary['chi2_per_bin']:.3f}, RMS residual {primary['rms_ppm']:.1f} ppm and methane
volume mixing ratio {10**primary['log10_CH4_VMR']:.4f}.
This is a real-data compatibility result, NOT a calibrated composition retrieval.
The saved MDN and flow were deliberately NOT applied outside their observation
contract. Their earlier calibration failures remain unchanged.

Across the three separately fitted data products, the best attained methane
VMRs are {100 * 10**primary['log10_CH4_VMR']:.1f}% (CDS),
{100 * 10**best_reductions[0]['log10_CH4_VMR']:.1f}% (FIREFLy), and
{100 * 10**best_reductions[1]['log10_CH4_VMR']:.1f}% (exoTEDRF).
Even the three original CDS starts give similar fit quality but different
water abundances. This is a warning against treating one good spectrum fit as
a unique atmospheric solution. The primary temperature parameter also reaches
its lower search boundary. Neither agreement with a paper nor low residuals
remove these issues.

## What was actually run

- 3 predeclared CDS initializations and 8 assumption/instrument sensitivity fits.
- 2 exploratory higher-cloud CDS initializations after unchanged cloud coordinates
  were noticed in the first fits. These are not relabelled as predeclared.
- 2 initializations for each of two independent reduction pipelines, FIREFLy and
  exoTEDRF, using all four instrument/order R100 tables from each pipeline.
- {checked['completed_runs']} total finished fits, {checked['native_fit_calls']} valid native fit calls,
  {checked['invalid_attempts']} physically rejected calls and {checked['scipy_successes']} optimizer-success flags.
  A finished run is not necessarily a converged or global optimization result.
- {len(interiors)} fixed-composition/age interior compatibility attempts, with
  {len(recovered)} solutions inside the declared envelope-fraction range. Failed
  examples are retained. All successful radius matches agree within 1e-9 Earth radii.
- Flat-spectrum comparisons with the same instrument-offset penalties, three
  separate real data products, six vector/PNG figures and all raw run records.

## What joint means here

In the existing model, interior composition and age affect the measurements
only through the common 10-bar radius. We first fit this boundary together
with atmospheric parameters and mass. We then invert the unchanged interior
surrogate at that fitted radius to find compatible solid/envelope/age examples.
This is a factorization of the forward model, not a new neural network or an
interior posterior. The examples share the same atmosphere and mass, so the
model predicts the same spectrum. It does not identify a unique interior.

The mass search (3 to 14 Earth masses) extends beyond the old 1 to 8 training
range. The algebraic interior relation is numerically extended, not validated
as an EOS or evolutionary model. This limitation prevents claims of measured
interior water or envelope fractions. Interior and atmospheric water inventories
are still independent in this surrogate.

## Real observations and likelihood

The CDS Figure 4 table contains 167 observations: NIRISS O1/O2 and NIRSpec
NRS1/NRS2. The eight Schmidt et al. FIREFLy/exoTEDRF raw tables are separately
archived. For each alternative pipeline, exactly one first order-2 bin is
excluded by full-bin wavelength support, not by depth or fit residual. See
the all-row mask CSVs and reduction_table_audit.json for exact retained counts.
These reductions reuse the same underlying transits and are fitted separately;
their likelihoods are not multiplied as independent observations.

Native pRT depths are integrated directly into each observed finite bin.
There is no interpolation of noisy real data into the 100-bin training layout.
Integration assumes flat throughput and stellar flux within each bin. The
absolute spectrum supplies radius information, so no broadband transit radius
is added as an independent 10-bar radius likelihood.

The mass measurement is 8.63 +/- 1.35 Earth masses, with stellar radius fixed
at 0.4445 solar radii unless explicitly varied. Quoted asymmetric depth errors
enter a two-piece quadratic likelihood approximation. Spectral bins are
treated as independent. NRS1 and NRS2 offsets are profiled with N(0,50^2)
ppm penalties and +/-300 ppm bounds, relative to NIRISS. This is profiling,
not nuisance marginalization. Pressure is 1e-6 to 100 bar on 100 layers, the
reference radius is at 10 bar, and variable gravity is enabled. All native
opacity files are the previously pinned files. Kappa_IR, intrinsic temperature,
N2/background chemistry, and each run's gamma are fixed as declared in the plan.

## Run results

These are point fits. There are no uncertainty bars on our inferred abundances.
Chi2/N is per fitted spectral bin, not reduced chi2. Objective selection also
includes mass and offset penalties. Local solver stopping criteria do not
certify identifiability, correct uncertainties or a global optimum.

| Run | N | Spectral chi2/N | log CH4 VMR | log CO2 VMR | log H2O VMR | Solver success | Near boundary |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
{row_text}

The best of the three original starts is {primary['name']}. Near-boundary
parameters in that fit: {', '.join(primary['boundary_parameters']) or 'none'}.
Boundary flags use a distance less than 1% of the declared search range.
The temperature parameter is an irradiation parameter of the Guillot profile,
not the limb temperature reported by other retrievals. Do not directly compare
those quantities as if their definitions matched. Cloud coordinates that
remain unchanged can indicate insensitive local fits, not a cloud measurement.
The higher-cloud starts explicitly probe a different local regime.

## Comparison with published work

Madhusudhan et al. (2023) report log10 CH4 VMR -1.74 with lower/upper 68%
uncertainties 0.69/0.59 dex. Schmidt et al. (2025) report a 1-sigma methane
range [-2.14,-0.53] across their analysis, and no robust CO2 or DMS detection.
Our point estimates are contextual comparisons to those summaries, not
matched-posterior replication. The data products, opacity treatment, temperature
structure, included gases, priors and stellar models are not identical.

{reference_text}

Agreement of a point with a broad published interval does not establish
accuracy. A flat-spectrum fit is a descriptive baseline only. Its worse
objective must not be converted into a molecular detection significance:
we have not compared full models with and without each molecule, marginalized
nuisances, or accounted for all alternatives. We do not claim detection or
absence of DMS, oceans, life, or a measured interior water fraction.

## Why the trained ML model was not deployed directly

Its mass range ends at 8 Earth masses, below the observed central mass. It
also conditions on a different fixed star, noise process, spectral layout and
scalar-radius definition. Reporting conditional-flow samples after simply
resampling the real spectrum would hide these changes. The full network's
failed calibration rule is a further reason not to label its real-data
intervals as reliable. No MDN/flow checkpoint or old result was retrained or
altered in this study. This real-case fit is a diagnostic precursor to a
planet-specific ML experiment, not that experiment itself.

## Main caveats

1. No real-data posterior sampling, evidence or uncertainty calibration was done.
2. Some point fits hit bounds or exhaust their iteration budget; every solver
   flag and boundary warning is retained. The original temperature floor is
   260 K for the irradiation parameter, and the solution may depend on it.
3. Only H2O/CO2/CH4 line opacities are present, with H2/He Rayleigh scattering
   and CIA. Missing gases, hazes, stellar heterogeneity and correlated noise
   could alter atmospheric estimates. No biosignature inference is possible.
4. The pressure-10-bar interior surrogate is not a validated EOS/evolution
   boundary. Compatible interiors are illustrative model examples only.
5. The compact hydrostatic/CIA-domain restriction excludes colder or more
   extended cases. It is not evidence that all retained atmospheres are physical.
6. Stellar radius, temperature-profile parameters and N2 are not fully
   marginalized. The 0.41 solar-radius sensitivity is an alternative modelling
   choice used by a published framework, not a 1-sigma uncertainty variation.
7. Independent reduction pipelines process the same observations. They are not
   independent measurements, and fit-quality statistics across different bin
   counts and error conventions are not a universal ranking of pipelines.
8. No global search or reference posterior establishes the best solution. A
   good local spectral fit may still have biased or nonunique parameters.

## Best next ML experiment

Use these observation operators to build a dedicated K2-18 b simulation set
with stellar-radius treatment, an adequately broad mass prior, actual bin
uncertainties, instrument offsets and temperature/chemistry choices declared
before training. Use the same generative contract for MDN, flow and a
conventional likelihood reference. Start with atmospheric variables and a
common boundary radius rather than pretending that all interior coordinates
are independently identifiable. Validate on new synthetic cases at the actual
observational setup, then apply the frozen model to both independent reductions.
Require calibration and native posterior-predictive checks before reporting
real-planet intervals. A full EOS/evolution model and water-inventory coupling
remain necessary for stronger interior claims.

## Sources

- CDS Figure 4 spectrum: https://cdsarc.cds.unistra.fr/ftp/J/AJ/170/257/fig4.dat
- Stevenson et al. (2025): https://doi.org/10.3847/1538-3881/ae0338
- Schmidt et al. (2025), system properties/Table 3 and methane/Section IV.2.2:
  https://arxiv.org/html/2501.18477v2
- Author-supplied independent reductions: https://doi.org/10.5281/zenodo.14735689
- Madhusudhan et al. (2023): https://arxiv.org/abs/2309.05566

## Files and reproducibility

Read WHAT_TO_TELL_INSTRUCTOR.md first, then this report and the figure PDF.
reports/ contains numerical tables; runs/ contains every saved local fit,
history, physical checks and invalid-call record; data/ contains the public
inputs and explicit selection masks. Source snapshots and hashes are retained.
The earlier sealed studies are unchanged. REPRODUCE.sh lists the commands.
UI/UX guidance influenced marker redundancy, clear units, readable labels and
the explicit distinction between published intervals and our point fits.
'''
    (ROOT / 'REAL_CASE_REPORT.md').write_text(report)
    brief = f'''# What to tell your instructor

I extended the project to real K2-18 b observations using the same native
atmospheric simulator and shared interior-atmosphere boundary. I integrated
the model into the actual observed bins rather than reshaping the observations
to look like the training set.

The primary spectrum has 167 bins. Our local fit gives chi2 per bin
{primary['chi2_per_bin']:.2f}, with a methane volume mixing ratio of roughly
{100 * 10**primary['log10_CH4_VMR']:.1f}%. This can be compared with published
atmospheric estimates, but it is a fitted point, not an uncertainty-calibrated
measurement. The other two reduction products give about
{100 * 10**best_reductions[0]['log10_CH4_VMR']:.1f}% and
{100 * 10**best_reductions[1]['log10_CH4_VMR']:.1f}%, so the point estimate is not
reduction-independent. I also ran two independently reduced versions of the same
transits and tested instrument offsets, mass, thermal structure, stellar
radius, instrument selection and high-cloud initializations.

The important limitation is that the existing full neural model is not ready
for this observation contract: its mass training range ends below the planet's
central measured mass, its binning/noise differ, and its earlier calibration
test failed. I therefore did not present extrapolated MDN or flow samples as
a valid posterior. The current real-data result is a forward-model
compatibility and sensitivity study within the ML project's simulator.

Different interior compositions and ages can reproduce the same fitted
boundary radius in our surrogate. This demonstrates why a good spectrum fit
alone does not determine the interior water content. The temperature-boundary
warning and all non-converged local fits remain visible in the report.

My contribution is the audited synthetic ML benchmark plus a reproducible
real-data compatibility test. The next step is matched, planet-specific ML
training and calibration, not a claim that I have measured an ocean or life.
'''
    (ROOT / 'WHAT_TO_TELL_INSTRUCTOR.md').write_text(brief)
    (ROOT / 'START_HERE.md').write_text('''# K2-18 b real-data follow-up

Roddur Das, 2211091.

1. WHAT_TO_TELL_INSTRUCTOR.md: short explanation and limits.
2. K2_18b_Real_Case_Figures.pdf: six figures, including the actual spectrum fit.
3. REAL_CASE_REPORT.md: methods, all results, literature context and caveats.
4. reports/fit_summary.csv: all 17 local runs, including solver/boundary flags.
5. reports/compatible_interior_examples.csv: examples, NOT a posterior.
6. EXPERIMENT_PLAN.md and REDUCTION_FOLLOWUP_PLAN.md: original scope and amendment.
7. data/, runs/, logs/, evidence/, source/: raw reproducibility material.

This is a real-data use of the joint FORWARD MODEL. The saved neural MDN/flow
was not deployed outside its training and calibration contract. No calibrated
real-planet posterior is claimed. Keep this distinction in the presentation.
''')
    reproduce = '''#!/usr/bin/env bash
set -euo pipefail
cd /home/roddur/mlwork1/coupled_retrieval
PYTHON=/home/roddur/miniconda3/envs/SBI/bin/python
"$PYTHON" -m pytest tests/test_real_case.py -q
"$PYTHON" scripts/k218_real_case.py run --workers 4 --max-nfev 35
"$PYTHON" scripts/fetch_k218_reductions.py
"$PYTHON" scripts/k218_reduction_followup.py
"$PYTHON" scripts/build_k218_case_delivery.py
"$PYTHON" scripts/check_k218_native_results.py
'''
    (ROOT / 'REPRODUCE.sh').write_text(reproduce)
    (ROOT / 'REPRODUCE.sh').chmod(0o755)
    for path in [Path(__file__), case.REPO / 'scripts/fetch_k218_reductions.py',
                 case.REPO / 'scripts/k218_reduction_followup.py', case.REPO / 'tests/test_real_case.py',
                 case.REPO / 'scripts/check_k218_native_results.py']:
        shutil.copy2(path, ROOT / 'source' / path.name)
    checked['compatible_interior_examples'] = len(recovered)
    checked['primary_fit'] = primary['name']
    checked['figure_pages'] = 6
    checked['plan_sha256'] = sha256_file(ROOT / 'EXPERIMENT_PLAN.md')
    checked['followup_plan_sha256'] = sha256_file(ROOT / 'REDUCTION_FOLLOWUP_PLAN.md')
    write_json_atomic(checked, ROOT / 'evidence/delivery_checks.json')
    print(json.dumps(checked, indent=2))


if __name__ == '__main__':
    build()
