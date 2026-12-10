"""Fresh-process native rechecks of saved real-data fits and joint factorization."""

from __future__ import annotations

import json

import k218_real_case as case
import numpy as np
import pandas as pd

from coupled_retrieval.data.real_case import interior_radius
from coupled_retrieval.reproducibility import write_json_atomic


def main():
    case.initialize()
    records = [json.loads(p.read_text()) for p in (case.ROOT / 'runs').glob('*/result.json')]
    primary = min([r for r in records if r['name'].startswith('baseline_start')],
                  key=lambda x: x['objective'])
    targets = [primary]
    for pipeline in ['FIREFLy', 'exoTEDRF']:
        targets.append(min([r for r in records if r['name'].startswith(pipeline)],
                           key=lambda x: x['objective']))
    checked = []
    for record in targets:
        source = record['setting'].get('data_source', 'CDS')
        case.FRAME = pd.read_csv(case.ROOT / ('data/observations.csv' if source == 'CDS'
                                             else f'data/{source}_observations.csv'))
        case.RESPONSE = case.NATIVE_WAVE = None
        theta = [record['parameters'][p] for p in case.PARAMETERS]
        predicted, _ = case.spectrum(theta, record['setting'])
        saved = np.load(case.ROOT / 'runs' / record['name'] / 'fit_arrays.npz')['physical_depth']
        delta = float(np.max(np.abs(predicted - saved)))
        np.testing.assert_allclose(predicted, saved, rtol=0, atol=1e-6)
        checked.append(dict(run=record['name'], maximum_recompute_difference_ppm=delta,
                            bins=len(predicted)))
    case.FRAME = pd.read_csv(case.ROOT / 'data/observations.csv')
    case.RESPONSE = case.NATIVE_WAVE = None
    theta = [primary['parameters'][p] for p in case.PARAMETERS]
    base, _ = case.spectrum(theta, {})
    examples = pd.read_csv(case.ROOT / 'reports/compatible_interior_examples.csv')
    examples = examples.loc[examples['compatible'] & (examples['age_gyr'] == 5.)]
    matched = []
    for _, row in examples.iterrows():
        hhe = row['f_hhe']
        solid = np.array([row['f_iron'], row['f_rock'], row['f_water']]) / (1 - hhe)
        altered = theta.copy()
        altered[0] = interior_radius(theta[6], solid, hhe, theta[1], row['age_gyr'])
        predicted, _ = case.spectrum(altered, {})
        delta = float(np.max(np.abs(predicted - base)))
        np.testing.assert_allclose(predicted, base, rtol=0, atol=1e-6)
        matched.append(dict(f_water=row['f_water'], f_hhe=hhe, age_gyr=row['age_gyr'],
                            R10_from_interior=altered[0], maximum_spectral_difference_ppm=delta))
    write_json_atomic(dict(status='passed', recomputed_fits=checked,
                           joint_interior_examples=matched,
                           interpretation='Fresh native deterministic forward checks, not posterior predictive coverage or EOS validation'),
                      case.ROOT / 'evidence/native_rechecks.json')
    print('Fresh native fits and compatible-interior spectra agree within 1e-6 ppm.')


if __name__ == '__main__':
    main()
