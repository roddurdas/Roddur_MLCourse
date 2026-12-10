"""Write a factual artifact inventory; does not infer scientific equivalence."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
from vasist.settings import ROOT

items=[('1','results/schematics/fig01_pipeline.png','Recreated schematic; optional pRT benchmark inset'),
       ('2','results/smoke/figures/fig02_corner_and_PT.png','Physical pilot; requires trained posterior; MultiNest comparison is separate'),
       ('3','results/smoke/figures/fig03_posterior_predictive.png','Physical pilot posterior predictive spectra'),
       ('4','results/smoke/figures/fig04_cloudless_counterfactual.png','Physical pilot cloudless counterfactual'),
       ('5','results/smoke/figures/fig05_coverage.png','Physical pilot held-out coverage, not a calibration claim'),
       ('A.1','results/schematics/figA01_change_of_variables.png','Recreated analytic schematic')]
lines=['# Reproduction status','',f'Inventory updated: {datetime.now(timezone.utc).isoformat()}','',
       '**The entire paper has not yet been numerically reproduced.** This workspace supplies source, tables, references and a runnable physical workflow. Long experiments and scientific equivalence must be assessed separately.','',
       '| Figure | Local artifact | Interpretation |','|---|---|---|']
with (ROOT/'tables/figure_inventory.csv').open('w',newline='') as file:
    writer=csv.writer(file,lineterminator='\n');writer.writerow(['figure','path','exists','interpretation'])
    for number,path,meaning in items:
        exists=(ROOT/path).exists(); writer.writerow([number,path,exists,meaning])
        lines.append(f'| {number} | '+(f'[{path}]({path})' if exists else 'Not computed yet')+f' | {meaning} |')
lines+=['','Tables 1–2 are transcribed in `tables/`; original PDF pages and authors\' saved notebook images are under `references/` and are not recomputed scientific results.','']
benchmark=ROOT/'results/preparation/benchmark_timing.json'
if benchmark.exists():
    b=json.loads(benchmark.read_text())
    lines += [f'Real pRT 3 benchmark: {b["bins"]} bins, peak flux {b["flux_max"]:.5g} W m^-2 µm^-1; initialization plus first spectrum {b["seconds"]:.2f} s.','']
environment=ROOT/'results/environment.json'
if environment.exists():
    b=json.loads(environment.read_text());lines += [f'CUDA available: {b["cuda_available"]}. CPU worker/torch thread cap: 30.','']
for profile in ['pilot','paper']:
    path=ROOT/f'runs/{profile}_job/status.json'
    if path.exists():
        state=json.loads(path.read_text());lines += [f'{profile.capitalize()} job: **{state["status"]}**, stage `{state.get("stage","unknown")}`. Live details: `{path.relative_to(ROOT)}`; per-stage logs in its directory.','']
lines += ['Run `.venv/bin/python scripts/report_status.py` to refresh this snapshot. See [README.md](README.md) for commands and [the audit](docs/REPRODUCTION_AUDIT.md) for differences from the published experiment.','']
(ROOT/'STATUS.md').write_text('\n'.join(lines))
