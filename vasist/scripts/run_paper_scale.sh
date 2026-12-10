#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${VASIST_AFFINITY_LIMITED:-0}" != 1 ]; then
  exec bash scripts/with_30_cores.sh bash scripts/run_paper_scale.sh "$@"
fi
if [ -f .env.local ]; then source .env.local; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PYTHON_BIN="${VASIST_PYTHON:-.venv/bin/python}"
"$PYTHON_BIN" -m vasist.cli prepare
"$PYTHON_BIN" -m vasist.cli generate --samples 12000000 --workers 30 --out data/paper
"$PYTHON_BIN" -m vasist.cli train --data data/paper/spectra.h5 --out runs/paper --threads "${VASIST_TORCH_THREADS:-30}"
# Parallel MultiNest ranks each execute the same Python callback.
"${VASIST_MPIEXEC:-mpiexec}" --bind-to none -n 30 "$PYTHON_BIN" -m vasist.cli nested --data data/paper/spectra.h5 --out runs/multinest
"$PYTHON_BIN" -m vasist.cli evaluate --data data/paper/spectra.h5 --checkpoint runs/paper/best.pt --out results/paper --multinest runs/multinest/posterior.npz
"$PYTHON_BIN" -m vasist.cli schematics
