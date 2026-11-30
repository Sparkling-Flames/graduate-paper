"""Extract the earliest qualifying opening from every official ZIP member by HTTP Range.

The only stopping criterion is the source clock and availability of all six channels.
Completed stretches shorter than 96 s are preserved for the frozen evaluator to decide.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from io import BytesIO
from pathlib import Path, PurePosixPath
from threading import Lock
from zipfile import ZipFile
import csv
import re
import struct
import time
import zlib

import numpy as np
import pandas as pd
import requests

from download import URL, SIZE

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/HAR_PMD_openings"
TAIL = 600_000
COLS = ["Time", "LAccX", "LAccY", "LAccZ", "GyrX", "GyrY", "GyrZ", "GraX", "GraY", "GraZ"]
pause_lock = Lock()
resume_at = 0.


def request(start, end):
    global resume_at
    with pause_lock:
        delay = resume_at-time.monotonic()
    if delay > 0:
        time.sleep(delay)
    response = requests.get(URL, params={"range": f"{start}-{end}"},
                            headers={"Range": f"bytes={start}-{end}"},
                            timeout=(15, 60), stream=True)
    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
        if response.status_code in (429,503):
            with pause_lock:
                resume_at=max(resume_at,time.monotonic()+int(response.headers.get("Retry-After","65")))
        response.close()
        raise IOError(f"Unverified official bytes {start}-{end}, status {response.status_code}")
    return response


def roster():
    path = DATA / "central.tail"
    if not path.exists() or path.stat().st_size != TAIL:
        with request(SIZE-TAIL, SIZE-1) as r:
            path.write_bytes(r.content)
    with ZipFile(BytesIO(path.read_bytes())) as archive:
        members = archive.infolist()
        directory = {}
        for entry in members:
            entry.header_offset += SIZE-TAIL
            directory[entry.filename] = entry
    matched = []
    for name, entry in directory.items():
        m = re.fullmatch(r"data_publish/(\d+)/phone/(\d+)_(\w+)_phone_(indoor|outdoor)\.csv", name)
        if not m:
            continue
        person, recorded, activity, env = m.groups()
        if person != recorded:
            raise ValueError(name)
        matched.append(dict(record=PurePosixPath(name).stem, person=int(person), activity=activity,
                            environment=env, member=name, entry=entry,
                            device_entry=directory[f"data_publish/{person}/device.txt"],
                            os_entry=directory.get(f"data_publish/{person}/os_version.txt")))
    assert len(matched) == 1440 and len({r['person'] for r in matched}) == 120
    return sorted(matched, key=lambda r: (r["person"], r["activity"], r["environment"]))


def local_header(data, entry):
    n, x = struct.unpack_from("<HH", data, 26)
    if data[:4] != b"PK\x03\x04" or data[30:30+n].decode() != entry.filename or entry.compress_type != 8:
        raise IOError(entry.filename)
    return 30+n+x


def blocks_from(start, end):
    failures = 0
    while start <= end:
        try:
            with request(start,end) as response:
                for block in response.iter_content(32768):
                    start += len(block)
                    yield block
            if start <= end:
                raise IOError("Short range")
        except (OSError, requests.RequestException):
            failures += 1
            if failures == 8:
                raise
            time.sleep(min(60, 2**failures))


def finished_segment(values):
    valid = np.flatnonzero(np.isfinite(values[:, :7]).all(axis=1))
    t = values[valid, 0]
    cuts = (np.diff(valid) != 1) | (np.diff(t) <= 0) | (np.diff(t) > .150000001)
    return any(t[s[-1]]-t[s[0]] >= 96.0 for s in np.split(np.arange(len(t)), np.flatnonzero(cuts)+1) if len(s)>1)


def extract(row, first_for_person):
    dest = DATA / (row["record"] + ".npz")
    if dest.is_file():
        return
    entry = row["entry"]
    # The earliest phone member follows the two metadata members for this person.
    first_byte = row["device_entry"].header_offset if first_for_person else entry.header_offset
    inner = entry.header_offset - first_byte
    if not 0 <= inner < 4096:
        raise ValueError(f"Unexpected metadata layout for {entry.filename}")
    last_byte = min(SIZE-1, entry.header_offset + entry.compress_size + 4095)
    with closing(blocks_from(first_byte,last_byte)) as blocks:
        first = next(blocks)
        head = local_header(first[inner:], entry)
        if first_for_person:
            meta = []
            for key in ("device_entry", "os_entry"):
                e = row[key]
                if e is None:
                    meta.append("")
                    continue
                offset = e.header_offset-first_byte
                local = local_header(first[offset:], e)
                b = first[offset+local:offset+local+e.compress_size]
                raw = zlib.decompress(b, -15)
                assert (zlib.crc32(raw) & 0xffffffff) == e.CRC
                meta.append(raw.decode("utf-8-sig").strip())
            (DATA / f"{row['person']}.txt").write_text("\n".join(meta), encoding="utf-8")
        inflate = zlib.decompressobj(-15)
        plain = bytearray(inflate.decompress(first[inner+head:]))
        bytes_read = len(first)
        next_check = max(64000, entry.file_size * .163)
        while True:
            if len(plain) >= next_check or inflate.eof:
                stop = len(plain) if inflate.eof else plain.rfind(b"\n")+1
                frame = pd.read_csv(BytesIO(plain[:stop]), usecols=COLS)
                values = frame[COLS].to_numpy(np.float64)
                if inflate.eof:
                    if len(plain) != entry.file_size or zlib.crc32(plain) & 0xffffffff != entry.CRC:
                        raise IOError(f"Invalid complete CSV: {entry.filename}")
                    break
                if finished_segment(values):
                    break
                next_check = len(plain) + max(64000, entry.file_size * .04)
            b = next(blocks, None)
            if b is None:
                raise IOError(f"Unexpected ZIP stream end: {entry.filename}")
            plain.extend(inflate.decompress(b))
            bytes_read += len(b)
    tmp = dest.with_suffix(".writing.npz")
    np.savez_compressed(tmp, values=values, whole=inflate.eof, source_start=first_byte,
                        source_bytes=bytes_read, full_csv_bytes=entry.file_size)
    tmp.replace(dest)


def job(args):
    row, first = args
    for attempt in range(7):
        try:
            return extract(row, first)
        except (OSError, requests.RequestException) as exc:
            if attempt == 6:
                raise
            print(f"{row['record']} retry {attempt+1}: {exc}", flush=True)
            time.sleep(min(65, 3 * 2**attempt))


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    rows = roster()
    first = {p:min(r["entry"].header_offset for r in rows if r["person"]==p)
             for p in {r["person"] for r in rows}}
    with (HERE/"members.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["record","person","activity","environment","member","header_offset","compress_size","file_size"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k:r[k] for k in ("record","person","activity","environment","member")}, 
                             **{k:getattr(r["entry"],k) for k in ("header_offset","compress_size","file_size")}})
    with ThreadPoolExecutor(max_workers=48) as pool:
        jobs = [pool.submit(job, (r, first[r["person"]] == r["entry"].header_offset)) for r in rows]
        for index, future in enumerate(as_completed(jobs), 1):
            future.result()
            if index % 12 == 0:
                print(f"{index}/{len(rows)} complete", flush=True)
