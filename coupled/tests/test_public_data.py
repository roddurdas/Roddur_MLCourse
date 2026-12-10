"""Offline tests for public K2-18 b spectrum ingestion."""

from __future__ import annotations

import hashlib
import io
import json

import pytest

from coupled_retrieval.data.public_data import (
    CANONICAL_SPECTRUM_COLUMNS,
    CDSParseError,
    ChecksumMismatchError,
    PublicSource,
    fetch_public_source,
    load_cds_fig4,
    load_public_sources,
    parse_cds_fig4,
)

CDS_FIXTURE = """
# Instrument Wave Width Depth e_Depth E_Depth
Inst Wave Width Depth e_Depth E_Depth
O1   0.72 0.01 2.900E-03 2.200E-05 2.800E-05
O2   0.83 0.01 2.950D-03 3.100D-05 3.300D-05  # inline note
NRS1 2.90 0.02 3.010e-03 4.000e-05 4.500e-05
NRS2 5.15 0.02 2.880E-03 5.000E-05 5.900E-05
""".lstrip()


def _source(*, sha256: str | None = None) -> PublicSource:
    return PublicSource(
        key="fixture",
        title="Fixture",
        data_url="https://example.invalid/fig4.dat",
        catalog_url="https://example.invalid/readme",
        article_doi="https://doi.org/10.3847/1538-3881/ae0338",
        observation_doi="https://doi.org/10.17909/gka1-z164",
        citation="Fixture citation",
        license="CC-BY-4.0",
        parser="cds_aj_170_257_fig4",
        sha256=sha256,
    )


def _opener_for(payload: bytes, calls: list[object]):
    def opener(request, *, timeout):
        calls.append((request.full_url, timeout))
        return io.BytesIO(payload)

    return opener


def test_parse_cds_fig4_converts_asymmetric_errors_to_ppm() -> None:
    frame = parse_cds_fig4(CDS_FIXTURE)

    assert tuple(frame.columns[:4]) == CANONICAL_SPECTRUM_COLUMNS
    assert frame["instrument"].tolist() == ["O1", "O2", "NRS1", "NRS2"]
    assert frame["wavelength_um"].tolist() == [0.72, 0.83, 2.9, 5.15]
    assert frame["depth_ppm"].tolist() == pytest.approx([2900, 2950, 3010, 2880])
    assert frame["uncertainty_minus_ppm"].tolist() == pytest.approx([22, 31, 40, 50])
    assert frame["uncertainty_plus_ppm"].tolist() == pytest.approx([28, 33, 45, 59])
    assert str(frame["instrument"].dtype) == "string"


@pytest.mark.parametrize(
    "bad_row, message",
    [
        ("O1 0.72 0.01 2.9E-3 -2E-5 3E-5", "non-negative"),
        ("O1 0.72 0.01", "expected 6 fields"),
        ("O1 nan 0.01 2.9E-3 2E-5 3E-5", "must be finite"),
    ],
)
def test_parse_cds_fig4_rejects_malformed_rows(bad_row: str, message: str) -> None:
    with pytest.raises(CDSParseError, match=message):
        parse_cds_fig4(bad_row)


def test_registry_contains_primary_provenance() -> None:
    source = load_public_sources()["k218b_jwst_stevenson2025"]

    assert source.data_url.endswith("/J/AJ/170/257/fig4.dat")
    assert source.article_doi.endswith("/10.3847/1538-3881/ae0338")
    assert source.observation_doi.endswith("/10.17909/gka1-z164")
    assert source.sha256 == (
        "d4d8d24a58e7736440b3edc2e4870d108a292d4d0843a94ce8627db23546cd56"
    )


def test_fetch_streams_verifies_parses_and_writes_provenance(tmp_path) -> None:
    payload = CDS_FIXTURE.encode("ascii")
    expected = hashlib.sha256(payload).hexdigest()
    calls: list[object] = []
    destination = tmp_path / "fig4.dat"

    result = fetch_public_source(
        _source(sha256=expected),
        destination,
        opener=_opener_for(payload, calls),
        chunk_size=13,
    )

    assert calls == [("https://example.invalid/fig4.dat", 60.0)]
    assert result.sha256 == expected
    assert result.byte_count == len(payload)
    assert destination.read_bytes() == payload
    assert len(load_cds_fig4(destination)) == 4
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert provenance["download"]["sha256"] == expected
    assert provenance["download"]["url"] == _source().data_url
    assert provenance["source"]["article_doi"].endswith("ae0338")
    assert not list(tmp_path.glob("*.part"))


def test_checksum_failure_leaves_no_destination_or_partial_file(tmp_path) -> None:
    payload = CDS_FIXTURE.encode("ascii")
    destination = tmp_path / "fig4.dat"

    with pytest.raises(ChecksumMismatchError, match="SHA-256 mismatch"):
        fetch_public_source(
            _source(),
            destination,
            expected_sha256="0" * 64,
            opener=_opener_for(payload, []),
        )

    assert not destination.exists()
    assert not list(tmp_path.iterdir())


def test_fetch_never_overwrites_without_explicit_permission(tmp_path) -> None:
    destination = tmp_path / "fig4.dat"
    destination.write_text("original", encoding="ascii")
    calls: list[object] = []

    with pytest.raises(FileExistsError, match="overwrite=True"):
        fetch_public_source(
            _source(),
            destination,
            opener=_opener_for(CDS_FIXTURE.encode("ascii"), calls),
        )

    assert destination.read_text(encoding="ascii") == "original"
    assert calls == []


def test_explicit_overwrite_retains_recoverable_backup(tmp_path) -> None:
    destination = tmp_path / "fig4.dat"
    destination.write_text("original", encoding="ascii")

    result = fetch_public_source(
        _source(),
        destination,
        overwrite=True,
        opener=_opener_for(CDS_FIXTURE.encode("ascii"), []),
    )

    assert result.backup_path is not None
    assert result.backup_path.read_text(encoding="ascii") == "original"
    assert len(load_cds_fig4(destination)) == 4
