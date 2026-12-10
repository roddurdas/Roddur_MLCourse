#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${VASIST_AFFINITY_LIMITED:-0}" != 1 ]; then
  exec bash scripts/with_30_cores.sh bash scripts/run_pilot.sh "$@"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHON_BIN="${VASIST_PYTHON:-.venv/bin/python}"
"$PYTHON_BIN" -m vasist.cli prepare
"$PYTHON_BIN" -m vasist.cli generate --samples 10000 --workers 30
# Compact is a pipeline pilot, not the published network or accuracy claim.
"$PYTHON_BIN" -m vasist.cli train --compact --epochs 64 --steps 64 --validation-steps 16 --batch-size 256 --threads 30
"$PYTHON_BIN" -m vasist.cli evaluate --posterior-samples 4096 --predictive-samples 64 --coverage-cases 100 --coverage-samples 256
"$PYTHON_BIN" -m vasist.cli schematics
