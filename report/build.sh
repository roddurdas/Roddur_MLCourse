#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
report_build_dir=$(mktemp -d)
trap 'rm -rf "$report_build_dir"' EXIT
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -outdir="$report_build_dir" -interaction=nonstopmode -halt-on-error Roddur_Das_CS460_Report.tex
elif command -v tectonic >/dev/null 2>&1; then
  tectonic --outdir "$report_build_dir" Roddur_Das_CS460_Report.tex
else
  pdflatex -output-directory="$report_build_dir" -interaction=nonstopmode -halt-on-error Roddur_Das_CS460_Report.tex
  pdflatex -output-directory="$report_build_dir" -interaction=nonstopmode -halt-on-error Roddur_Das_CS460_Report.tex
fi
cp "$report_build_dir/Roddur_Das_CS460_Report.pdf" .
