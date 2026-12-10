"""Check the lightweight submission without running simulations."""
from pathlib import Path
import hashlib
import json
import re
root = Path(__file__).resolve().parents[1]
tex = (root / 'report/Roddur_Das_CS460_Report.tex').read_text()
for name in re.findall(r'includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex):
    assert (root / 'report/figures' / name).is_file(), name
for row in json.loads((root / 'report/figure_sources.json').read_text()):
    p = root / 'report/figures' / row['figure']
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], p
state = json.loads((root / 'results/vasist/runs/paper_job/status.json').read_text())
assert state['status'] == 'stopped_for_submission'
assert not any(root.rglob('.env.local'))
print('Figure hashes, report dependencies and recorded stop state checked.')
