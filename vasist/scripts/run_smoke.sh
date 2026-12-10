#!/usr/bin/env bash
# Recreate the actual 2,000-spectrum engineering pilot distributed in results/smoke.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${VASIST_AFFINITY_LIMITED:-0}" != 1 ]; then
  exec bash scripts/with_30_cores.sh bash scripts/run_smoke.sh "$@"
fi
if [ -f .env.local ]; then source .env.local; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHON_BIN="${VASIST_PYTHON:-.venv/bin/python}"
"$PYTHON_BIN" -m vasist.cli prepare
"$PYTHON_BIN" -m vasist.cli generate --samples 2000 --workers 30 --out data/smoke
VASIST_RESUME=()
if [ -f runs/smoke/last.pt ]; then VASIST_RESUME=(--resume); fi
"$PYTHON_BIN" -m vasist.cli train --data data/smoke/spectra.h5 --out runs/smoke --compact \
  --epochs 32 --steps 16 --validation-steps 4 --batch-size 128 --threads 8 "${VASIST_RESUME[@]}"
"$PYTHON_BIN" -m vasist.cli evaluate --data data/smoke/spectra.h5 --checkpoint runs/smoke/best.pt \
  --out results/smoke --posterior-samples 1024 --predictive-samples 128 --coverage-cases 20 \
  --coverage-samples 128 --threads 8 --predictive-workers 8
"$PYTHON_BIN" -m vasist.cli schematics
"$PYTHON_BIN" scripts/report_status.py
