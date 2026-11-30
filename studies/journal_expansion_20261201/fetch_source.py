"""Fetch the official UCI training member without downloading other DAGHAR domains.

HTTP byte ranges and the ZIP central directory are checked; CRC32 is verified.
The resulting CSV is a source-data cache, not a modified full DAGHAR archive.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import hashlib
import json
import struct
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/api/records/13987073/files/standardized_view.zip/content"
SIZE = 191454525
MEMBER = "standardized_view/UCI/train.csv"


def get_range(start, end):
    with urlopen(Request(f"{URL}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"}), timeout=90) as r:
        assert r.status == 206, r.status
        assert r.headers["Content-Range"] == f"bytes {start}-{end}/{SIZE}", r.headers
        b = r.read()
    assert len(b) == end - start + 1
    return b


def main():
    tail_start = SIZE - 131072
    tail = get_range(tail_start, SIZE - 1)
    with tempfile.TemporaryFile() as f:
        f.truncate(SIZE)
        f.seek(tail_start)
        f.write(tail)
        with ZipFile(f) as z:
            info = z.getinfo(MEMBER)
    start = info.header_offset
    header = get_range(start, start + 4095)
    assert header[:4] == b"PK\x03\x04"
    n, extra = struct.unpack_from("<HH", header, 26)
    assert header[30:30+n].decode() == MEMBER
    payload_start = start + 30 + n + extra
    payload = get_range(payload_start, payload_start + info.compress_size - 1)
    assert info.compress_type == 8
    raw = zlib.decompress(payload, -15)
    assert len(raw) == info.file_size
    assert zlib.crc32(raw) == info.CRC
    dest = ROOT / "data/journal_expansion_source/UCI/train.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    provenance = dict(url=URL, archive_size=SIZE, member=MEMBER,
                      header_offset=start, compressed_bytes=info.compress_size,
                      uncompressed_bytes=info.file_size, crc32=info.CRC,
                      sha256=hashlib.sha256(raw).hexdigest())
    (Path(__file__).parent / "source_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(dest, json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
