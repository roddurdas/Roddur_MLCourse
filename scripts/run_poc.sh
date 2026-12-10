#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../coupled"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m coupled_retrieval.cli.poc "$@"
