"""Seal the delivery only after jobs, exports and visual review are finished."""

import json
import os
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coupled_retrieval.reproducibility import sha256_file

ROOT = Path(
    os.environ.get(
        "COUPLED_REVIEW_OUTPUT",
        str(Path(__file__).resolve().parents[2] / "presentation3_results_2026-10-26"),
    )
)


def main():
    state = json.loads((ROOT / "evidence/run_status.json").read_text())
    if state.get("active") or state.get("pending") or state.get("external_jobs"):
        raise RuntimeError("Do not seal a running study")
    if not (ROOT / "Presentation_3.pdf").exists():
        raise RuntimeError("Presentation has not been built")
    (ROOT / "evidence/seal.json").write_text(
        json.dumps(
            dict(
                sealed_at_utc=datetime.now(UTC).isoformat(),
                scope="Numerical outputs and presentation archive after final review",
            ),
            indent=2,
        )
        + "\n"
    )
    zip_path = ROOT / "Presentation_3_Portable.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if (
                not path.is_file()
                or path.suffix == ".zip"
                or path.name == "SHA256SUMS.txt"
            ):
                continue
            relative = path.relative_to(ROOT)
            if relative.parts[0] in ("data", "runs"):
                continue
            archive.write(path, str(relative))
    files = [
        path
        for path in sorted(ROOT.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS.txt"
    ]
    (ROOT / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_file(path)}  {path.relative_to(ROOT)}\n" for path in files)
    )
    print(
        json.dumps(
            dict(files_hashed=len(files), portable_bytes=zip_path.stat().st_size)
        )
    )


if __name__ == "__main__":
    main()
