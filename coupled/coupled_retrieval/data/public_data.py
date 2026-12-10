"""Verified ingestion of public K2-18 b transmission-spectrum data.

The supported table is ``fig4.dat`` from the CDS catalogue
`J/AJ/170/257 <https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/AJ/170/257>`_.
It contains the data behind Figure 4 of Stevenson et al. (2025),
`doi:10.3847/1538-3881/ae0338
<https://doi.org/10.3847/1538-3881/ae0338>`_. The underlying JWST observations
are archived by MAST under `doi:10.17909/gka1-z164
<https://doi.org/10.17909/gka1-z164>`_.

Network access is never performed on import or while parsing a local table.
Downloads are opt-in, streamed through SHA-256, parsed before publication, and
committed with an atomic rename. Existing files are retained unless the caller
explicitly requests replacement; replaced files are moved to a timestamped
backup so the operation remains recoverable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import yaml

CANONICAL_SPECTRUM_COLUMNS = (
    "wavelength_um",
    "depth_ppm",
    "uncertainty_minus_ppm",
    "uncertainty_plus_ppm",
)
"""Columns required by the retrieval-facing spectrum interface."""

SOURCE_COLUMNS = (
    *CANONICAL_SPECTRUM_COLUMNS,
    "wavelength_half_width_um",
    "instrument",
)

DEFAULT_SOURCE_KEY = "k218b_jwst_stevenson2025"
DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "public_sources.yaml"
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class PublicDataError(RuntimeError):
    """Base exception for public-data ingestion failures."""


class SourceRegistryError(PublicDataError):
    """Raised when the public-source registry is invalid."""


class CDSParseError(PublicDataError, ValueError):
    """Raised when a CDS ``fig4.dat`` row is malformed or unphysical."""


class ChecksumMismatchError(PublicDataError):
    """Raised when downloaded bytes do not match an expected SHA-256 digest."""


@dataclass(frozen=True)
class PublicSource:
    """Immutable description of a public research data product."""

    key: str
    title: str
    data_url: str
    catalog_url: str
    article_doi: str
    observation_doi: str
    citation: str
    license: str
    parser: str
    sha256: str | None = None

    @classmethod
    def from_mapping(cls, key: str, raw: Mapping[str, Any]) -> PublicSource:
        """Validate and construct a registry entry.

        Args:
            key: Stable registry identifier.
            raw: YAML mapping for one source.

        Returns:
            Validated source description.

        Raises:
            SourceRegistryError: If required metadata is absent or invalid.
        """

        required = {
            "title",
            "data_url",
            "catalog_url",
            "article_doi",
            "observation_doi",
            "citation",
            "license",
            "parser",
        }
        missing = sorted(required.difference(raw))
        if missing:
            raise SourceRegistryError(f"Source {key!r} is missing fields: {missing}.")

        values = {name: str(raw[name]).strip() for name in required}
        empty = sorted(name for name, value in values.items() if not value)
        if empty:
            raise SourceRegistryError(f"Source {key!r} has empty fields: {empty}.")

        for field_name in ("data_url", "catalog_url"):
            parsed = urlparse(values[field_name])
            if parsed.scheme != "https" or not parsed.netloc:
                raise SourceRegistryError(
                    f"Source {key!r} field {field_name!r} must be an HTTPS URL."
                )

        digest_raw = raw.get("sha256")
        digest = None if digest_raw in (None, "") else str(digest_raw).lower()
        if digest is not None and _SHA256_PATTERN.fullmatch(digest) is None:
            raise SourceRegistryError(
                f"Source {key!r} sha256 must contain 64 hexadecimal characters."
            )

        return cls(key=key, sha256=digest, **values)


@dataclass(frozen=True)
class FetchResult:
    """Paths and integrity metadata produced by a successful fetch."""

    data_path: Path
    provenance_path: Path
    sha256: str
    byte_count: int
    backup_path: Path | None = None


def load_public_sources(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, PublicSource]:
    """Load the versioned YAML registry without accessing the network.

    Args:
        registry_path: Location of ``public_sources.yaml``.

    Returns:
        Source records keyed by their stable identifiers.

    Raises:
        SourceRegistryError: If the registry is missing or malformed.
    """

    path = Path(registry_path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise SourceRegistryError(
            f"Unable to load source registry {path}: {error}"
        ) from error

    if not isinstance(raw, Mapping) or raw.get("schema_version") != 1:
        raise SourceRegistryError(
            f"Source registry {path} must be a schema_version: 1 mapping."
        )
    sources_raw = raw.get("sources")
    if not isinstance(sources_raw, Mapping) or not sources_raw:
        raise SourceRegistryError(f"Source registry {path} has no sources mapping.")

    sources: dict[str, PublicSource] = {}
    for key, source_raw in sources_raw.items():
        if not isinstance(key, str) or not isinstance(source_raw, Mapping):
            raise SourceRegistryError("Each source must be a named YAML mapping.")
        sources[key] = PublicSource.from_mapping(key, source_raw)
    return sources


def _parse_float(token: str, *, line_number: int, field: str) -> float:
    """Parse decimal or Fortran-style exponential notation."""

    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError as error:
        raise CDSParseError(
            f"Line {line_number}: invalid {field} value {token!r}."
        ) from error
    if not np.isfinite(value):
        raise CDSParseError(f"Line {line_number}: {field} must be finite, got {value}.")
    return value


def parse_cds_fig4(lines: str | Iterable[str]) -> pd.DataFrame:
    """Parse the CDS ``J/AJ/170/257/fig4.dat`` fixed-width table.

    CDS defines six fields: instrument, central wavelength (micron), bin
    half-width (micron), fractional transit depth, lower error, and upper
    error. Whitespace parsing is deliberately used instead of hard-coded byte
    slices so harmless spacing changes do not corrupt values. Transit depths
    and both asymmetric errors are converted from fractions to ppm.

    Args:
        lines: Complete table text or an iterable of text lines.

    Returns:
        DataFrame containing the four canonical retrieval columns followed by
        ``wavelength_half_width_um`` and ``instrument`` provenance columns.

    Raises:
        CDSParseError: If there are no data rows or a row is malformed.
    """

    iterable = lines.splitlines() if isinstance(lines, str) else lines
    records: list[dict[str, str | float]] = []

    for line_number, raw_line in enumerate(iterable, start=1):
        line = raw_line.split("#", maxsplit=1)[0].strip()
        if not line or line.startswith(("!", ";")):
            continue
        fields = line.split()
        if fields[0].lower() in {"inst", "instrument"}:
            continue
        if len(fields) != 6:
            raise CDSParseError(
                f"Line {line_number}: expected 6 fields, found {len(fields)}: "
                f"{raw_line.rstrip()!r}."
            )

        instrument = fields[0]
        wavelength = _parse_float(
            fields[1], line_number=line_number, field="wavelength"
        )
        half_width = _parse_float(
            fields[2], line_number=line_number, field="wavelength half-width"
        )
        depth = _parse_float(fields[3], line_number=line_number, field="depth")
        error_minus = _parse_float(
            fields[4], line_number=line_number, field="lower uncertainty"
        )
        error_plus = _parse_float(
            fields[5], line_number=line_number, field="upper uncertainty"
        )

        if wavelength <= 0 or half_width <= 0:
            raise CDSParseError(
                f"Line {line_number}: wavelength and half-width must be positive."
            )
        if not 0 < depth < 1:
            raise CDSParseError(
                f"Line {line_number}: fractional transit depth must lie in (0, 1)."
            )
        if error_minus < 0 or error_plus < 0:
            raise CDSParseError(
                f"Line {line_number}: uncertainties must be non-negative."
            )

        records.append(
            {
                "wavelength_um": wavelength,
                "depth_ppm": depth * 1e6,
                "uncertainty_minus_ppm": error_minus * 1e6,
                "uncertainty_plus_ppm": error_plus * 1e6,
                "wavelength_half_width_um": half_width,
                "instrument": instrument,
            }
        )

    if not records:
        raise CDSParseError("The CDS table contains no data rows.")

    frame = pd.DataFrame.from_records(records, columns=SOURCE_COLUMNS)
    frame["instrument"] = frame["instrument"].astype("string")
    return frame


def load_cds_fig4(path: str | Path) -> pd.DataFrame:
    """Load and parse a local CDS ``fig4.dat`` file without network access."""

    source_path = Path(path)
    try:
        text = source_path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as error:
        raise PublicDataError(
            f"Unable to read CDS table {source_path}: {error}"
        ) from error
    return parse_cds_fig4(text)


def _normalise_expected_sha256(value: str | None) -> str | None:
    if value is None:
        return None
    digest = value.strip().lower()
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ValueError("expected_sha256 must contain 64 hexadecimal characters.")
    return digest


def _write_json_atomic(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_public_source(
    source: PublicSource,
    destination: str | Path,
    *,
    expected_sha256: str | None = None,
    overwrite: bool = False,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
    opener: Callable[..., BinaryIO] = urlopen,
) -> FetchResult:
    """Download, verify, validate, and atomically publish a public table.

    Args:
        source: Registry record supplying the HTTPS URL and provenance.
        destination: Raw-table destination.
        expected_sha256: Optional trusted digest. If omitted, the registry digest
            is used when one is published. The observed digest is always recorded.
        overwrite: Replace an existing destination after moving it to a backup.
        timeout: Network timeout in seconds.
        chunk_size: Streaming read size in bytes.
        opener: Injectable ``urlopen``-compatible callable for offline tests.

    Returns:
        Fetch result containing paths, size, digest, and any backup path.

    Raises:
        FileExistsError: If the destination exists without ``overwrite=True``.
        ChecksumMismatchError: If a trusted digest does not match.
        PublicDataError: If the response is empty or the parser rejects it.
    """

    if timeout <= 0 or chunk_size <= 0:
        raise ValueError("timeout and chunk_size must be positive.")
    trusted_digest = _normalise_expected_sha256(expected_sha256)
    registry_digest = _normalise_expected_sha256(source.sha256)
    if trusted_digest and registry_digest and trusted_digest != registry_digest:
        raise ValueError("Explicit and registry SHA-256 digests disagree.")
    trusted_digest = trusted_digest or registry_digest

    destination_path = Path(destination)
    if destination_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to replace {destination_path}; pass overwrite=True explicitly."
        )
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.",
        suffix=".part",
        dir=destination_path.parent,
    )
    temporary_path = Path(temporary_name)
    digest = hashlib.sha256()
    byte_count = 0
    backup_path: Path | None = None

    try:
        request = Request(
            source.data_url,
            headers={"User-Agent": "coupled-retrieval-public-data/0.1"},
        )
        with (
            os.fdopen(descriptor, "wb") as output,
            opener(request, timeout=timeout) as response,
        ):
            status = getattr(response, "status", 200)
            if status is not None and int(status) >= 400:
                raise PublicDataError(
                    f"Source {source.key!r} returned HTTP status {status}."
                )
            while True:
                block = response.read(chunk_size)
                if not block:
                    break
                output.write(block)
                digest.update(block)
                byte_count += len(block)
            output.flush()
            os.fsync(output.fileno())

        if byte_count == 0:
            raise PublicDataError(f"Source {source.key!r} returned an empty response.")
        observed_digest = digest.hexdigest()
        if trusted_digest is not None and observed_digest != trusted_digest:
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {source.key!r}: expected {trusted_digest}, "
                f"observed {observed_digest}."
            )

        if source.parser != "cds_aj_170_257_fig4":
            raise PublicDataError(f"Unsupported parser {source.parser!r}.")
        load_cds_fig4(temporary_path)

        if destination_path.exists():
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup_path = destination_path.with_name(
                f"{destination_path.name}.bak-{stamp}"
            )
            counter = 1
            while backup_path.exists():
                backup_path = destination_path.with_name(
                    f"{destination_path.name}.bak-{stamp}-{counter}"
                )
                counter += 1
            os.replace(destination_path, backup_path)

        try:
            os.replace(temporary_path, destination_path)
        except Exception:
            if backup_path is not None and not destination_path.exists():
                os.replace(backup_path, destination_path)
            raise

        provenance_path = destination_path.with_suffix(
            destination_path.suffix + ".provenance.json"
        )
        provenance = {
            "schema_version": 1,
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
            "source": asdict(source),
            "download": {
                "url": source.data_url,
                "byte_count": byte_count,
                "sha256": observed_digest,
                "expected_sha256": trusted_digest,
            },
            "local": {
                "data_file": destination_path.name,
                "provenance_file": provenance_path.name,
                "backup_file": backup_path.name if backup_path else None,
            },
            "parsed_columns": list(SOURCE_COLUMNS),
        }
        _write_json_atomic(provenance, provenance_path)

        return FetchResult(
            data_path=destination_path,
            provenance_path=provenance_path,
            sha256=observed_digest,
            byte_count=byte_count,
            backup_path=backup_path,
        )
    finally:
        temporary_path.unlink(missing_ok=True)
