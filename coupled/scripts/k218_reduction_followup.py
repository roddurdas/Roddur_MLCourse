"""Exploratory independent-pipeline and high-cloud initialization fits."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import k218_real_case as case
import numpy as np
import pandas as pd

from coupled_retrieval.reproducibility import write_json_atomic


def prepare_tables():
    records = []
    for pipeline in ('FIREFLy', 'exoTEDRF'):
        blocks = []
        for instrument, fragment in [('O1', 'NIRISS_SOSS_Ord1'), ('O2', 'NIRISS_SOSS_Ord2'),
                                     ('NRS1', 'NIRSpec_G395H_NRS1'), ('NRS2', 'NIRSpec_G395H_NRS2')]:
            source = case.ROOT / 'data/independent_reductions' / f'K2-18b_{fragment}_{pipeline}_R100.dat'
            values = np.loadtxt(source)
            if values.ndim != 2 or values.shape[1] not in (4, 5):
                raise ValueError(f'Unexpected reduction table layout: {source}')
            wave, half, depth, error = values[:, :4].T
            if not np.isfinite(values).all() or np.any(half <= 0) or np.any(error <= 0) or np.any(depth <= 0):
                raise ValueError(f'Invalid reduction table values: {source}')
            block = pd.DataFrame(dict(wavelength_um=wave, wavelength_half_width_um=half,
                                      depth_ppm=1e6 * depth, uncertainty_minus_ppm=1e6 * error,
                                      uncertainty_plus_ppm=1e6 * error, instrument=instrument,
                                      source_file=source.name, source_row=np.arange(len(values))))
            block['selected'] = ((wave - half >= .605) & (wave + half <= 5.28))
            blocks.append(block)
        full = pd.concat(blocks, ignore_index=True)
        selected = full.loc[full['selected']].copy()
        full.to_csv(case.ROOT / f'data/{pipeline}_all_rows_with_mask.csv', index=False)
        selected.to_csv(case.ROOT / f'data/{pipeline}_observations.csv', index=False)
        records.append(dict(pipeline=pipeline, raw_bins=len(full), retained_bins=len(selected),
                            excluded_bins=int((~full['selected']).sum()),
                            selection='Full bin inside [0.605,5.28] micrometres; independent of observed depth',
                            instrument_counts=selected.groupby('instrument').size().to_dict()))
    write_json_atomic(dict(datasets=records), case.ROOT / 'evidence/reduction_table_audit.json')


def extra_fit(job):
    pipeline, name, initial = job
    if case.native.RT is None:
        case.initialize()
    if pipeline:
        case.FRAME = pd.read_csv(case.ROOT / f'data/{pipeline}_observations.csv')
    else:
        case.FRAME = case.load_cds_fig4(case.ROOT / 'data/k218b_jwst_fig4.dat')
    case.RESPONSE = case.NATIVE_WAVE = None
    return case.fit((name, initial, dict(data_source=pipeline or 'CDS', exploratory=True), 35))


def main():
    prepare_tables()
    baseline = [json.loads((case.ROOT / f'runs/baseline_start{j}/result.json').read_text()) for j in range(3)]
    best = min(baseline, key=lambda r: r['objective'])
    initial = [best['parameters'][name] for name in case.PARAMETERS]
    cloudy = initial.copy()
    cloudy[1], cloudy[5] = 400., -4.
    high = cloudy.copy()
    high[5] = -5.
    jobs = [(None, 'exploratory_cloud_start_minus4', cloudy),
            (None, 'exploratory_cloud_start_minus5', high)]
    for pipeline in ('FIREFLy', 'exoTEDRF'):
        jobs.extend([(pipeline, f'{pipeline}_start0', initial),
                     (pipeline, f'{pipeline}_start1', cloudy)])
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(extra_fit, jobs))
    write_json_atomic(dict(status='complete', fits=len(results), exploratory=True,
                           baseline_source=best['name']), case.ROOT / 'evidence/reduction_followup_status.json')


if __name__ == '__main__':
    main()
