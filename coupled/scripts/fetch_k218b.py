#!/usr/bin/env python3
"""List or explicitly download the public K2-18 b JWST spectrum.

The default source is the CDS table ``J/AJ/170/257/fig4.dat`` associated with
Stevenson et al. (2025), https://doi.org/10.3847/1538-3881/ae0338. Running the
command without ``--download`` only prints registry metadata and never opens a
network connection.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from coupled_retrieval.data.public_data import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    DEFAULT_SOURCE_KEY,
    PublicDataError,
    fetch_public_source,
    load_public_sources,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the safe-by-default command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Explicitly permit network access and download the selected source.",
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE_KEY)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "raw" / "k218b_jwst_fig4.dat",
    )
    parser.add_argument(
        "--sha256",
        help="Trusted expected SHA-256 digest; mismatch aborts before publication.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing file after retaining a timestamped backup.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run metadata listing or the explicitly authorized download."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        sources = load_public_sources(args.registry)
        if args.source not in sources:
            available = ", ".join(sorted(sources))
            parser.error(f"unknown source {args.source!r}; available: {available}")
        source = sources[args.source]

        if not args.download:
            payload = {
                "network_access": False,
                "message": "Metadata only. Re-run with --download to fetch bytes.",
                "source": asdict(source),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0

        result = fetch_public_source(
            source,
            args.output,
            expected_sha256=args.sha256,
            overwrite=args.overwrite,
            timeout=args.timeout,
        )
        payload = {
            "network_access": True,
            "data_path": str(result.data_path),
            "provenance_path": str(result.provenance_path),
            "sha256": result.sha256,
            "byte_count": result.byte_count,
            "backup_path": str(result.backup_path) if result.backup_path else None,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (OSError, PublicDataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
