#!/usr/bin/env python3
"""Generate claim-aware publication-style previews from completed PoC runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from coupled_retrieval.inference.publication_preview import (
    generate_publication_preview,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render vector PDF and 300 DPI PNG previews from leakage-free PoC "
            "artifacts."
        )
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=(
            Path("artifacts/poc_noleak_seed42"),
            Path("artifacts/poc_noleak_seed43"),
            Path("artifacts/poc_noleak_seed44"),
        ),
        help="Independent PoC artifact directories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/publication_preview"),
        help="Destination for PDFs, PNGs, and the provenance manifest.",
    )
    parser.add_argument(
        "--public-spectrum",
        type=Path,
        default=Path("data/public/k218b_jwst_fig4.dat"),
        help="Verified public CDS spectrum table; omit with --no-public-spectrum.",
    )
    parser.add_argument(
        "--no-public-spectrum",
        action="store_true",
        help="Skip the separate public-data-only spectrum figure.",
    )
    return parser


def main() -> int:
    """Run the publication-preview command line interface."""

    args = _parser().parse_args()
    public_spectrum = None if args.no_public_spectrum else args.public_spectrum
    manifest = generate_publication_preview(
        args.runs,
        args.output,
        public_spectrum_path=public_spectrum,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
