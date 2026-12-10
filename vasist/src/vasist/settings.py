"""Published settings and the released code's latent parameterization."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ['C/O', 'Fe/H', 'log_pquench', 'log_X_cb_Fe(c)', 'log_X_cb_MgSiO3(c)',
         'fsed', 'log_kzz', 'sigma_lnorm', 'log_g', 'R_pl', 'T_int',
         'T3', 'T2', 'T1', 'alpha', 'log_delta']
LABELS = ['C/O', '[Fe/H]', r'$\log P_{quench}$', r'$\log\tilde X_{Fe}$',
          r'$\log\tilde X_{MgSiO_3}$', r'$f_{sed}$', r'$\log K_{zz}$',
          r'$\sigma_g$', r'$\log g$', r'$R_P/R_J$', r'$T_{int}$',
          r'$u_3$', r'$u_2$', r'$u_1$', r'$\alpha$', r'$u_P$']
LOWER = np.array([.1, -1.5, -6, -2.3, -2.3, 0, 5, 1.05, 2, .9, 300, 0, 0, 0, 1, 0])
UPPER = np.array([1.6, 1.5, 3, 1, 1, 10, 13, 3, 5.5, 2, 2300, 1, 1, 1, 2, 1])
BENCHMARK = np.array([.55, 0, -5, -.86, -.65, 3, 8.5, 2, 3.75, 1, 1063.6,
                      .26, .29, .32, 1.39, .48])
# Code value is chosen deliberately; PDF Section 3.2 prints 0.1257e-17.
SIGMA_CODE = 1.25754e-17
SIGMA_PAPER = .1257e-17
SCALE = 1e16
# Explicit current database mapping. Several line lists changed since pRT 2;
# see docs/REPRODUCTION_AUDIT.md. Broad wavelength ranges avoid narrow table prompts.
SPECIES = ['1H2-16O__HITEMP', 'C-O-NatAbund__HITEMP', '12C-1H4__YT34to10',
           '14N-1H3__CoYuTe', '12C-16O2__UCL-4000', '1H2-32S__AYT2',
           '51V-16O__VOMYT', 'Ti-O-NatAbund__McKemmish', '31P-1H3__SAlTY',
           '23Na__Allard', '39K__Allard']
RANGES = ['0.1-250', '0.1-250', '0.3-50', '0.3-50', '0.3-50', '0.3-50',
          '0.3-50', '0.1-250', '0.3-50', '0.1-250', '0.1-250']
CLOUDS = ['MgSiO3(s)_crystalline_000__DHS.R39_0.1-250mu',
          'Fe(s)_crystalline_000__DHS.R39_0.1-250mu']
CIA = ['H2--H2-NatAbund__BoRi.R831_0.6-250mu',
       'H2--He-NatAbund__BoRi.DeltaWavenumber2_0.5-500mu']

def physical(theta):
    """Convert latent u's to physical T1,T2,T3,log(delta); pressure in cgs."""
    t = np.array(theta, dtype=float, copy=True)
    tc = (.75 * t[..., 10] ** 4 * (.1 + 2 / 3)) ** .25
    t[..., 11] = tc * (1 - t[..., 11])
    t[..., 12] = t[..., 11] * (1 - t[..., 12])
    t[..., 13] = t[..., 12] * (1 - t[..., 13])
    t[..., 15] = -t[..., 14] * (3 + 5 * t[..., 15])
    return t

def prior(rng, n):
    return rng.uniform(LOWER, UPPER, (n, 16))

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + '\n')
