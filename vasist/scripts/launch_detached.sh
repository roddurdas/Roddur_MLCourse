#!/usr/bin/env bash
# Start one paper/pilot supervisor in its own session; PID and stage state are saved.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env.local ]; then source .env.local; fi
exec .venv/bin/python - "$@" <<'PY'
import json,os,subprocess,sys
from pathlib import Path
profile=sys.argv[1] if len(sys.argv)>1 else 'paper'
if profile not in ['paper','pilot']:raise SystemExit('profile must be paper or pilot')
directory=Path('runs')/(profile+'_job');directory.mkdir(parents=True,exist_ok=True)
status=directory/'status.json'
if status.exists():
    old=json.loads(status.read_text())
    if old.get('status')=='running':
        try:os.kill(old['pid'],0)
        except ProcessLookupError:pass
        else:raise SystemExit(f'Supervisor already running: PID {old["pid"]}')
with (directory/'supervisor.log').open('a') as log:
    process=subprocess.Popen(['bash','scripts/with_30_cores.sh',sys.executable,
        'scripts/run_supervised.py','--profile',profile],stdin=subprocess.DEVNULL,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(directory/'pid').write_text(str(process.pid)+'\n')
print(json.dumps(dict(profile=profile,pid=process.pid,status_file=str(status),
                     log_directory=str(directory),max_cpu_affinity=30)))
PY
