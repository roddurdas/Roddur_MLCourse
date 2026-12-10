"""Fetch/rebin the real pRT tables. Serial preparation avoids concurrent downloads."""
import importlib.metadata as meta
import importlib.util
from pathlib import Path
import os
import platform
import time
from .settings import SPECIES, RANGES, CLOUDS, CIA, dump, digest
from .simulator import configure

def prepare(args):
    path = configure(args.input_data)
    path.mkdir(parents=True, exist_ok=True)
    from petitRADTRANS.opacities.opacities import CorrelatedKOpacity,CloudOpacity,CIAOpacity
    from petitRADTRANS.cli import prt_cli
    # Per-block progress produces huge logs; preserve start/end download messages.
    prt_cli._reporthook=lambda *a,**k:None
    # Uses official pRT downloader and the current database; selection is explicit
    # where the paper specified a line list. pRT defaults for remaining species
    # are recorded in opacity_manifest.json, not claimed identical to pRT 2.
    CorrelatedKOpacity.exo_k_multiple_rebin_from_species(
        [f'{s}.R1000_{r}mu' for s,r in zip(SPECIES,RANGES)], 400)
    # exo-k guesses a main isotope for natural-abundance metadata. Preserve
    # the species identity of the input table in the filename (data unchanged).
    for prefix,correct in [('12C-16O-NatAbund__','C-O-NatAbund__'),
                           ('48Ti-16O-NatAbund__','Ti-O-NatAbund__')]:
        for f in path.rglob(prefix+'*.R400_*'):
            target=f.with_name(f.name.replace(prefix,correct,1))
            if not target.exists(): f.rename(target)
    for s in CLOUDS: CloudOpacity.find(species=s,search_online=True)
    for s in CIA: CIAOpacity.find(species=s,search_online=True)
    from petitRADTRANS.chemistry.pre_calculated_chemistry import pre_calculated_equilibrium_chemistry_table
    pre_calculated_equilibrium_chemistry_table.load(path_input_data=str(path))
    from .simulator import Simulator
    from .settings import BENCHMARK
    start = time.time()
    sim = Simulator(path)
    w,f = sim(BENCHMARK)
    import numpy as np
    destination = Path(args.out)
    destination.mkdir(parents=True,exist_ok=True)
    np.savez(destination/'benchmark.npz', wavelength_um=w, flux=f, theta=BENCHMARK)
    dump(destination/'benchmark_timing.json',dict(seconds=time.time()-start,bins=len(w),
                 flux_min=float(f.min()),flux_max=float(f.max()),backend='pRT3 port',
                 equivalent_to_published_simulator=False))
    manifest(path, destination/'opacity_manifest.json')

def manifest(path, output):
    files = sorted(Path(path).rglob('*.h5'))
    records=[dict(path=str(p.relative_to(path)),bytes=p.stat().st_size,sha256=digest(p)) for p in files]
    dump(output,records)
    dump(Path(path)/'manifest.json',records)

def doctor(args):
    import torch
    packages={}
    for name in ['numpy','scipy','torch','petitRADTRANS','lampe','zuko','species','exo-k','pymultinest']:
        try: packages[name] = meta.version(name)
        except meta.PackageNotFoundError: packages[name] = None
    path=Path(args.input_data)
    report=dict(python=platform.python_version(),platform=platform.platform(),
                cpu_count=os.cpu_count(),allowed_cpu_count=len(os.sched_getaffinity(0)),
                max_workers=30,cuda_available=torch.cuda.is_available(),packages=packages,
                input_data=str(path.resolve()),input_data_exists=path.is_dir(),
                opacity_h5_count=len(list(path.rglob('*.h5'))) if path.exists() else 0,
                missing_packages=[k for k,v in packages.items() if v is None])
    if args.probe:
        try:
            from .simulator import Simulator
            from .settings import BENCHMARK
            start=time.time(); w,f=Simulator(path)(BENCHMARK)
            report['simulation_probe']=dict(ok=True,bins=len(w),seconds=time.time()-start)
        except Exception as exc:
            report['simulation_probe']=dict(ok=False,error=repr(exc))
    dump(args.out,report)
    import json
    print(json.dumps(report,indent=2))
