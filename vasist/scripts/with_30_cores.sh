#!/usr/bin/env bash
# Restrict an entire command/process tree to the first 30 permitted logical CPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${VASIST_PYTHON:-.venv/bin/python}"
VASIST_CPU_LIST="$($PYTHON_BIN -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:30])))')"
export VASIST_AFFINITY_LIMITED=1
exec taskset -c "$VASIST_CPU_LIST" "$@"
