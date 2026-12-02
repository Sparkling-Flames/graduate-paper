"""Fetch the unique RLVS ZIP members from the public Kaggle release, retaining its compression."""
import io
import json
import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[2] / "data/video_har"
URL = "https://www.kaggle.com/api/v1/datasets/download/mohamedmustafa/real-life-violence-situations-dataset"
CHUNK = 8 * 1024**2


def read_range(url, span):
    for attempt in range(4):
        try:
            req = Request(url, headers={"Range": "bytes=" + span, "User-Agent": "kaggle-api/1.7.4"})
            with urlopen(req, timeout=60) as response:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or not match:
                    raise ValueError("Server did not serve a byte range")
                first, last, size = map(int, match.groups())
                if not span.startswith("-") and span != f"{first}-{last}":
                    raise ValueError("Server returned a different byte range")
                buf = response.read(last - first + 2)
                if len(buf) != last - first + 1:
                    raise IOError("Short download")
                return buf, size, response.geturl()
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 + attempt)


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    dest = DATA / "rlvs.zip"
    if dest.exists():
        raise SystemExit(f"Already present: {dest}")
    local_directory = DATA / "rlvs_directory.bin"
    if local_directory.exists():
        tail, url = local_directory.read_bytes(), URL
    else:
        tail, _, url = read_range(URL, "-65536")
    eocd = struct.unpack_from("<4s4H2IH", tail, tail.rindex(b"PK\x05\x06"))
    count, cd_length, cd_start = eocd[4:7]
    upstream_bytes = cd_start + cd_length + 22 + eocd[-1]
    directory = tail[:cd_length] if local_directory.exists() else read_range(url, f"{cd_start}-{cd_start + cd_length - 1}")[0]
    assert directory[:4] == b"PK\x01\x02" and len(directory) == cd_length
    records, offsets, copies = [], [], {}
    # ZipFile expands the ZIP64 member lengths stored in the central extra fields.
    with ZipFile(io.BytesIO(directory + tail[tail.rindex(b"PK\x05\x06"):])) as listing:
        for info in listing.infolist():
            key = info.filename.removeprefix("real life violence situations/")
            copies.setdefault(key, []).append((info.CRC, info.compress_size, info.file_size))
    cursor = 0
    for _ in range(count):
        vals = struct.unpack_from("<4s6H3I5H2I", directory, cursor)
        assert vals[0] == b"PK\x01\x02"
        n, extra, comment = vals[10:13]
        end = cursor + 46 + n + extra + comment
        name = directory[cursor+46:cursor+46+n].decode()
        canonical = name.removeprefix("real life violence situations/")
        assert canonical.startswith("Real Life Violence Dataset/")
        if name == canonical:
            records.append(directory[cursor:end])
        offsets.append((vals[-1], name == canonical))
        cursor = end
    assert cursor == len(directory) and count == 4000 and len(copies) == len(records) == 2000
    assert all(len(entries) == 2 and entries[0] == entries[1] for entries in copies.values())
    boundary = min(offset for offset, keep in offsets if not keep)
    assert all((offset < boundary) == keep for offset, keep in offsets)
    # All canonical local headers and their compressed payloads precede the duplicate tree.
    partial = DATA / "rlvs.zip.part"
    with partial.open("r+b" if partial.exists() else "w+b") as fp:
        start = min(fp.seek(0, 2), boundary)
        if start:
            anchor = max(0, start - 4096)
            fp.seek(anchor)
            overlap, size, url = read_range(url, f"{anchor}-{start-1}")
            assert size == upstream_bytes and fp.read(start-anchor) == overlap
        fp.seek(start)
        print(f"Unique compressed video bytes {boundary:,}; resuming at {start:,}", flush=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            for first in range(start, boundary, 5*CHUNK):
                spans = [f"{k}-{min(k+CHUNK,boundary)-1}" for k in range(first,min(first+5*CHUNK,boundary),CHUNK)]
                for block, _, _ in pool.map(lambda s: read_range(url,s), spans):
                    fp.write(block)
                fp.flush()
                print(fp.tell(), "/", boundary, flush=True)
        assert fp.tell() == boundary
        filtered = b"".join(records)
        fp.write(filtered)
        fp.write(struct.pack("<4s4H2IH", b"PK\x05\x06", 0,0,len(records),len(records),len(filtered),boundary,0))
        fp.truncate()
    with ZipFile(partial) as archive:
        assert set(archive.namelist()) == set(copies)
        for name in (archive.namelist()[0], archive.namelist()[-1]):
            archive.read(name)
    partial.replace(dest)
    (DATA/"rlvs_source.json").write_text(json.dumps(dict(source=URL,upstream_bytes=upstream_bytes,
        upstream_entries=count,unique_entries=len(copies),local_bytes=dest.stat().st_size),indent=2))
    print("Saved", dest.name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
