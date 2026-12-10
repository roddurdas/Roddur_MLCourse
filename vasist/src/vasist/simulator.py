"""pRT 3 port of upstream ees.py, never a surrogate or synthetic replacement.

The pRT 2.3.6 source is preserved in upstream/. Modern opacity releases and
rebinning may change results, so this is explicitly a methodological reproduction.
"""
from pathlib import Path
import numpy as np
from .settings import SPECIES, RANGES, CLOUDS, CIA, physical

def configure(path):
    from petitRADTRANS.config.configuration import petitradtrans_config_parser as cfg
    # In-memory override only: do not rewrite the user's global pRT configuration.
    path = Path(path).resolve()
    if path.name != 'input_data':
        raise ValueError('pRT input directory must be named input_data')
    cfg.set('Paths', 'prt_input_data_path', str(path))
    return path

class Simulator:
    def __init__(self, input_data, resolution=400):
        path = configure(input_data)
        from petitRADTRANS.radtrans import Radtrans
        from petitRADTRANS import physical_constants as c
        self.c = c
        self.atmosphere = Radtrans(
            pressures=np.logspace(-6, 3, 154),
            wavelength_boundaries=[.95, 2.45],
            line_species=[s + f'.R{resolution}_{r.split("-")[0]}-' +
                          (r.split('-')[1] if resolution==1000 else str(float(r.split('-')[1]))) + 'mu'
                          for s,r in zip(SPECIES,RANGES)],
            cloud_species=CLOUDS,
            rayleigh_species=['H2', 'He'],
            gas_continuum_contributors=CIA,
            scattering_in_emission=True,
            path_input_data=str(path),
        )

    def parameters(self, theta):
        from petitRADTRANS.retrieval.parameter import Parameter
        from .settings import NAMES
        p = dict(zip(NAMES, np.asarray(theta, dtype=float)))
        p['planet_radius'] = p.pop('R_pl') * self.c.r_jup_mean
        # pRT3 renamed equilibrium scaling; log_X_cb now means absolute mass
        # fraction and would silently implement a different physical model.
        p['eq_scaling_Fe(s)'] = p.pop('log_X_cb_Fe(c)')
        p['eq_scaling_MgSiO3(s)'] = p.pop('log_X_cb_MgSiO3(c)')
        p.update(D_pl=41.2925 * self.c.pc, pressure_scaling=10,
                 pressure_simple=100, pressure_width=3)
        return {k: Parameter(name=k, value=v, is_free_parameter=False) for k,v in p.items()}

    def __call__(self, theta):
        from petitRADTRANS.retrieval.models import emission_model_diseq
        wavelength, flux = emission_model_diseq(self.atmosphere, self.parameters(theta), amr=True)
        if wavelength is None or flux is None:
            raise ValueError('pRT returned no spectrum')
        wavelength, flux = np.asarray(wavelength), np.asarray(flux)
        order = np.argsort(wavelength)
        wavelength, flux = wavelength[order], flux[order]
        if flux.ndim != 1 or not np.isfinite(flux).all():
            raise ValueError('pRT returned an invalid spectrum')
        return wavelength, flux

    def pt(self, theta, pressure):
        from petitRADTRANS.physics import temperature_profile_function_ret_model
        t = physical(theta)
        return temperature_profile_function_ret_model((
            t[[13,12,11]], 10**t[15], t[14], t[10], np.asarray(pressure), t[1], t[0], True))
