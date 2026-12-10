"""Seal the small real-data study without modifying earlier archives."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import k218_real_case as case
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic


def main():
    root = case.ROOT
    checks = json.loads((root / 'evidence/delivery_checks.json').read_text())
    native = json.loads((root / 'evidence/native_rechecks.json').read_text())
    assert checks['status'] == native['status'] == 'passed'
    assert checks['completed_runs'] == 17
    assert '110 passed' in (root / 'logs/full_tests.log').read_text()
    dependencies = ['scripts/run_review_study.py', 'coupled_retrieval/data/public_data.py',
                    'coupled_retrieval/data/generate_spectra.py',
                    'coupled_retrieval/reproducibility.py', 'coupled_retrieval/__init__.py',
                    'coupled_retrieval/_version.py', 'requirements-full-lock.txt']
    matched = {}
    for relative in dependencies:
        source = case.REPO / relative
        destination = root / 'source/dependencies' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        old = case.SEALED / 'source' / relative
        digest = sha256_file(source)
        if old.exists():
            if digest != sha256_file(old):
                raise ValueError(f'Dependency differs from the sealed previous source: {relative}')
            matched[relative] = digest
    write_json_atomic(dict(stage='post-run dependency audit',
                           dependencies_matching_previous_sealed_source=matched),
                      root / 'evidence/dependency_source_audit.json')
    opacities = {str(p): sha256_file(p) for p in case.native.OPACITIES.rglob('*.h5')}
    previous = json.loads((case.SEALED / 'evidence/native_generation.json').read_text())['opacity_files']
    assert opacities == previous
    write_json_atomic(dict(status='passed', opacity_files=opacities,
                           compared_with_previous_sealed_generation=True),
                      root / 'evidence/opacity_audit.json')
    for folder in [case.SEALED, case.REPO.parent / 'presentation3_results_2026-10-26']:
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=folder, check=True)
    for path in root.glob('*.md'):
        assert '\u2014' not in path.read_text()
    shutil.copy2(Path(__file__), root / 'source' / Path(__file__).name)
    status = dict(status='COMPLETE_REVIEWED', completed_fits=17,
                  optimizer_success_flags=checks['scipy_successes'],
                  optimizer_forward_evaluations=checks['native_fit_calls'],
                  tests_passed=110, native_rechecks='passed', prior_archives_unchanged=True,
                  calibrated_neural_real_data_posterior=False,
                  scope='Real-data forward-model compatibility and sensitivity study',
                  portability='Includes small public spectra, fits, source and reports; requires the local repository, compatible environment and pinned external opacity files for recomputation.')
    write_json_atomic(status, root / 'evidence/finalization_status.json')
    package = root / 'K2_18b_Real_Case_Package.zip'
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.name not in {package.name, 'SHA256SUMS.txt', 'seal_delivery.log'}:
                archive.write(path, arcname=path.relative_to(root))
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
    manifest = '\n'.join(f'{sha256_file(path)}  {path.relative_to(root)}'
                         for path in sorted(root.rglob('*'))
                         if path.is_file() and path.name not in {'SHA256SUMS.txt', 'seal_delivery.log'})
    (root / 'SHA256SUMS.txt').write_text(manifest + '\n')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=root, check=True)
    print(json.dumps(status, indent=2))
    print('PACKAGE', package, package.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
