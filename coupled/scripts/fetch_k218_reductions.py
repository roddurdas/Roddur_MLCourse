"""Fetch only eight R100 spectra from the authors' large Zenodo ZIP.

HTTP ranges avoid downloading unrelated corner plots. Every extracted member
is verified against its ZIP CRC and uncompressed size; SHA256 is also recorded.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import sys
import zipfile
import zlib

import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from coupled_retrieval.reproducibility import sha256_file, write_json_atomic

ROOT = REPO.parent / 'k218_real_case_2026-10-29'
URL = 'https://zenodo.org/api/records/14735689/files/K2-18_reanalysis_data.zip/content'


def main():
    directory = ROOT / 'data/independent_reductions'
    directory.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, headers={'Range': 'bytes=-131072'}, timeout=45)
    response.raise_for_status()
    if response.status_code != 206:
        raise RuntimeError('Server did not honor byte-range request')
    content_range = response.headers['Content-Range']
    start = int(content_range.split()[1].split('-')[0])
    archive_size = int(content_range.split('/')[-1])
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    members = [x for x in archive.infolist() if x.filename.endswith('_R100.dat')
               and ('/FIREFLy/' in x.filename or '/exoTEDRF/' in x.filename)
               and '/NIR' in x.filename and not x.filename.startswith('__MACOSX')]
    if len(members) != 8:
        raise ValueError(f'Expected eight selected spectra, found {len(members)}')
    records, transferred = [], len(response.content)
    for info in members:
        absolute = info.header_offset + start
        header_response = requests.get(URL, headers={'Range': f'bytes={absolute}-{absolute + 29}'}, timeout=45)
        header_response.raise_for_status()
        if header_response.status_code != 206 or len(header_response.content) != 30:
            raise RuntimeError('Invalid local ZIP header response')
        header = struct.unpack('<4s5H3I2H', header_response.content)
        if header[0] != b'PK\x03\x04' or info.compress_type != zipfile.ZIP_DEFLATED:
            raise ValueError('Unsupported ZIP member format')
        compressed_start = absolute + 30 + header[-2] + header[-1]
        compressed_end = compressed_start + info.compress_size - 1
        fetched = requests.get(URL, headers={'Range': f'bytes={compressed_start}-{compressed_end}'}, timeout=45)
        fetched.raise_for_status()
        if fetched.status_code != 206 or len(fetched.content) != info.compress_size:
            raise RuntimeError('Incomplete compressed ZIP member')
        payload = zlib.decompress(fetched.content, -15)
        if len(payload) != info.file_size or zlib.crc32(payload) & 0xffffffff != info.CRC:
            raise ValueError('ZIP member size/CRC failed')
        destination = directory / Path(info.filename).name
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError('Existing reduction data differ; refuse overwrite')
        destination.write_bytes(payload)
        transferred += 30 + len(fetched.content)
        records.append(dict(member=info.filename, local=str(destination.relative_to(ROOT)),
                            bytes=len(payload), crc32=info.CRC, sha256=sha256_file(destination)))
        print(info.filename, '\n', payload[:250].decode('utf-8'), flush=True)
    write_json_atomic(dict(doi='https://doi.org/10.5281/zenodo.14735689', archive_url=URL,
                           archive_bytes=archive_size, transferred_bytes=transferred,
                           method='HTTP ranges, local headers, DEFLATE, verified ZIP CRC and size',
                           selection='All eight FIREFLy/exoTEDRF NIRISS order1/order2 and NIRSpec NRS1/NRS2 R100 spectra, selected before fitting.',
                           files=records), ROOT / 'evidence/independent_data_provenance.json')


if __name__ == '__main__':
    main()
