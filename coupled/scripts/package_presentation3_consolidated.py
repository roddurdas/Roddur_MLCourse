"""Build a small evidence/source attachment without touching sealed studies."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

BASE = Path('/home/roddur/mlwork1')
DEST = BASE / 'presentation3_consolidated_2026-11-12'
REPO = BASE / 'coupled_retrieval'
INDEX = []


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def copy(source, relative):
    source = Path(source)
    if not source.is_file() or source.is_symlink():
        return
    if source.stat().st_size > 3 * 1024 * 1024:
        raise ValueError(f'Unexpected large selected attachment: {source}')
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    INDEX.append(dict(file=str(relative), source=str(source), bytes=target.stat().st_size,
                      sha256=digest(target)))


def main():
    exact = BASE / 'Calibrated Joint Interior–Atmosphere Retrieval of Sub-Neptunes Presentation 2.pdf'
    copy(exact, Path('presentations/Presentation_2.pdf'))
    copy(BASE / 'presentation3_template.tex', Path('presentations/presentation3_template.tex'))
    copy(BASE / 'codex_build_prompt.md', Path('presentations/original_build_proposal.md'))
    copy(BASE / 'ML (4).pdf', Path('presentations/Earlier_ML4_reference.pdf'))
    text = subprocess.run(['pdftotext', '-layout', str(exact), '-'], check=True,
                          capture_output=True, text=True).stdout
    (DEST / 'presentations/Presentation_2_extracted_text.txt').write_text(text)
    stages = [('midway_presentation_2026-10-05', '01_presentation2_baseline'),
              ('presentation3_results_2026-10-26', '02_oct26_review'),
              ('presentation3_followup_2026-10-27', '03_oct27_followup'),
              ('k218_real_case_2026-10-29', '04_k218_real_case')]
    allowed_small = {'.md', '.pdf', '.tex', '.csv', '.json', '.yaml', '.yml', '.txt', '.log', '.sh'}
    for folder, label in stages:
        root = BASE / folder
        out = Path('results') / label
        for path in root.iterdir():
            if path.is_file() and path.suffix in {'.md', '.pdf', '.tex', '.sh'}:
                copy(path, out / path.name)
        for sub in ['reports', 'figures']:
            if (root / sub).exists():
                for path in (root / sub).iterdir():
                    if path.is_file() and path.suffix in (allowed_small | {'.png'}):
                        copy(path, out / sub / path.name)
        evidence = root / 'evidence'
        if evidence.exists():
            for path in evidence.iterdir():
                if path.is_file() and path.suffix in allowed_small and path.stat().st_size <= 1200000:
                    copy(path, out / 'evidence' / path.name)
        if (root / 'logs').exists():
            for path in (root / 'logs').iterdir():
                if path.is_file() and path.suffix in {'.log', '.txt'} and path.stat().st_size <= 150000:
                    copy(path, out / 'logs' / path.name)
        if (root / 'runs').exists():
            for path in (root / 'runs').glob('*/*.json'):
                if path.stat().st_size <= 1200000:
                    copy(path, out / 'run_metadata' / path.relative_to(root / 'runs'))
        if (root / 'source').exists():
            for path in (root / 'source').rglob('*'):
                if path.is_file() and path.suffix in {'.py', '.cpp', '.h', '.sh', '.yaml', '.yml', '.toml', '.md', '.txt', '.json'}:
                    copy(path, Path('frozen_source_snapshots') / label / path.relative_to(root / 'source'))
    for sub in ['coupled_retrieval', 'scripts', 'tests', 'config', 'docs']:
        for path in (REPO / sub).rglob('*'):
            if '__pycache__' in path.parts or not path.is_file():
                continue
            if path.suffix in {'.py', '.cpp', '.h', '.sh', '.yaml', '.yml', '.toml', '.md', '.txt'}:
                copy(path, Path('source_code') / path.relative_to(REPO))
    for name in ['README.md', 'pyproject.toml', 'setup.py', 'Dockerfile', 'environment.yml',
                 'environment-poc-lock.yml', 'requirements.txt', 'requirements-full.txt', 'requirements-full-lock.txt']:
        copy(REPO / name, Path('source_code') / name)
    copy(REPO / 'data/public_sources.yaml', Path('source_code/data/public_sources.yaml'))
    real = BASE / 'k218_real_case_2026-10-29/data'
    for path in real.rglob('*'):
        if path.is_file() and path.suffix in {'.dat', '.csv'} and path.stat().st_size < 1000000:
            copy(path, Path('results/04_k218_real_case/small_public_data') / path.relative_to(real))
    for name in ['REPRODUCE.sh', 'START_HERE.md', 'REAL_CASE_REPORT.md']:
        assert (DEST / 'results/04_k218_real_case' / name).exists()
    with (DEST / 'PACKAGE_INDEX.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['file', 'source', 'bytes', 'sha256'])
        writer.writeheader()
        writer.writerows(INDEX)
    exclusion = '''# Deliberately excluded from this attachment

- Trained weights and checkpoints: .pt, .pth, .ckpt.
- Posterior samples, large simulations and raw numerical arrays: .npz, .npy.
- Native opacity data: .h5/.hdf5, including the external pRT opacity directory.
- Conda/virtual environments, caches, Git history and compiled binaries.
- Old ZIP packages and other nested archives.
- Large training/raw-generation logs and duplicate historical preview folders.

Small run metrics, histories, solver results, reports, plotted results and public
real-spectrum tables are included. Source code is included, but rerunning full
training requires the omitted resources from the original workspace. The code
retains its original output paths; do not run reproduction scripts casually
against sealed archives. No original file was moved, deleted or modified.
'''
    (DEST / 'EXCLUDED_LARGE_FILES.md').write_text(exclusion)
    files = [p for p in DEST.rglob('*') if p.is_file() and p.name not in {'SHA256SUMS.txt', 'PACKAGE_CHECKS.json'}]
    forbidden = {'.pt', '.pth', '.ckpt', '.npz', '.npy', '.h5', '.hdf5', '.zip', '.pyc', '.so'}
    assert not [p for p in files if p.suffix in forbidden]
    assert digest(exact) == digest(DEST / 'presentations/Presentation_2.pdf')
    assert sum(p.stat().st_size for p in files) < 40 * 1024 * 1024
    for label, expected in [('02_oct26_review', 21), ('03_oct27_followup', 38), ('04_k218_real_case', 17)]:
        table_name = 'fit_summary.csv' if label == '04_k218_real_case' else 'run_summary.csv'
        with (DEST / 'results' / label / 'reports' / table_name).open() as stream:
            actual = len(list(csv.DictReader(stream)))
        assert actual == expected, (label, actual, expected)
    package = BASE / 'Presentation_3_Consolidated_Results_and_Source_2026-11-12.zip'
    checks = dict(status='passed', presentation2_exact_hash_match=True,
                  oct26_fit_records=21, oct27_fit_and_mixture_estimates=38,
                  k218_local_fit_records=17, new_presentation_created=False,
                  new_science_runs_executed=False, no_large_binary_results=True,
                  numerical_rubric_found=True, template_sections=6,
                  rubric_source='User-provided screenshot, transcribed in 05_RUBRIC_ALIGNMENT_AND_MISSING_CONTENT.md',
                  visible_rubric_marks=dict(work_beyond_midway1=5, science_enquiry=2, ml_enquiry=3),
                  copied_source_and_evidence_files=len(INDEX))
    (DEST / 'PACKAGE_CHECKS.json').write_text(json.dumps(checks, indent=2) + '\n')
    manifest_files = sorted(p for p in DEST.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (DEST / 'SHA256SUMS.txt').write_text('\n'.join(f'{digest(p)}  {p.relative_to(DEST)}' for p in manifest_files) + '\n')
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(DEST.rglob('*')):
            if path.is_file():
                archive.write(path, arcname=Path(DEST.name) / path.relative_to(DEST))
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=DEST, check=True)
    print(json.dumps(checks, indent=2))
    print('ZIP:', package)
    print('ZIP_BYTES:', package.stat().st_size)
    print('UNCOMPRESSED_BYTES:', sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file()))


if __name__ == '__main__':
    main()
