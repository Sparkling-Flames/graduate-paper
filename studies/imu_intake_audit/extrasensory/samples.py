"""Read only needed members of the public ZIP64 archives, one archive at a time."""
import argparse
import re
import struct
from pathlib import Path
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from check import HERE, MAG

BASE = "https://extrasensory.ucsd.edu/data/raw_measurements/ExtraSensory.raw_measurements."
SENSORS = ["raw_acc", "proc_gravity", "proc_gyro"]


def byte_range(session, url, span):
    r = session.get(url, headers={"Range": "bytes="+span}, timeout=(15, 180))
    r.raise_for_status()
    if r.status_code != 206:
        raise ValueError("The endpoint must support HTTP byte ranges.")
    return r.content


def directory(session, cache, sensor):
    url = BASE+sensor+".zip"
    path = cache/(sensor+".directory")
    if not path.exists():
        tail = byte_range(session, url, "-256")
        footer = struct.unpack_from("<4sQ2H2L4Q", tail, tail.rindex(b"PK\x06\x06"))
        start = footer[-1]
        data = byte_range(session, url, f"{start}-")
        assert data.startswith(b"PK\x01\x02") and len(data) == footer[-2]+98
        path.write_bytes(data)
    with ZipFile(path) as z:
        files = z.infolist()
    # zipfile considers a local copy of the central directory to start at zero.
    # Restore offsets relative to the complete remote archive.
    with path.open("rb") as f:
        f.seek(-98, 2)
        start = struct.unpack("<4sQ2H2L4Q", f.read(56))[-1]
    index = {}
    for item in files:
        if item.is_dir():
            continue
        parts = item.filename.split("/")
        match = re.match(r"(\d+)", parts[-1])
        if match:
            item.header_offset += start
            index[(parts[-2], int(match[1]))] = item
    if len(index) != len(files)-sum(f.is_dir() for f in files):
        raise ValueError("Unsupported raw member names: "+str(files[0].filename[-25:]))
    return index


def read_member(session, sensor, entry):
    # Include local header, filename and extra fields in a single request.
    start = entry.header_offset
    data = byte_range(session, BASE+sensor+".zip", f"{start}-{start+entry.compress_size+1023}")
    assert data.startswith(b"PK\x03\x04")
    n, extra = struct.unpack_from("<HH", data, 26)
    offset = 30+n+extra
    assert data[30:30+n].decode() == entry.filename
    payload = data[offset:offset+entry.compress_size]
    raw = zlib.decompress(payload, -15) if entry.compress_type == 8 else payload
    assert len(raw) == entry.file_size
    return raw


def platform_map(cache):
    with ZipFile(cache/"partition.zip") as z:
        out = {}
        for name in z.namelist():
            if "_test_" in name:
                platform = "android" if "_android_" in name else "iphone"
                for uid in z.read(name).decode().split():
                    assert uid not in out
                    out[uid] = platform
    assert len(out) == 60
    return out


def choose(cache, indices):
    platforms = platform_map(cache)
    chosen = []
    with ZipFile(cache/"features.zip") as z:
        for person, name in enumerate(sorted(z.namelist()), 1):
            uid = name.split(".")[0]
            with z.open(name) as f:
                d = pd.read_csv(f, compression="gzip", usecols=["timestamp",MAG,"proc_gyro:magnitude_stats:mean"])
            d = d.loc[np.isfinite(d[MAG])].sort_values("timestamp")
            d["key"] = [(uid, int(t)) for t in d.timestamp]
            valid_acc = d[d.key.map(indices["raw_acc"].__contains__)]
            all_streams = valid_acc.key.map(lambda k: all(k in indices[s] for s in SENSORS))
            valid = valid_acc[all_streams & valid_acc["proc_gyro:magnitude_stats:mean"].notna()]
            first = valid if len(valid) else valid_acc
            if not len(first):
                raise ValueError(f"No acceleration time series for person {person}")
            selections = [("opening",first.iloc[0])]
            if not (.75 <= d[MAG].median() <= 1.25 or 7.35 <= d[MAG].median() <= 12.26):
                nearest = (valid_acc[MAG]-d[MAG].median()).abs().idxmin()
                selections.append(("atypical_median", valid_acc.loc[nearest]))
            for role, row in selections:
                chosen.append((person, platforms[uid], role, row.key, row[MAG], int(row.name)))
    return chosen


def main(cache):
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.8,
                  status_forcelist=[429,500,502,503,504])))
    indices = {}
    for s in SENSORS:
        indices[s] = directory(session,cache,s)
        print(s,len(indices[s]),flush=True)
    chosen = choose(cache, indices)
    for s in SENSORS:
        existing = 0
        for person, platform, role, key, feature, row_index in chosen:
            path=cache/f"{person:02}_{role}_{s}.dat"
            if key in indices[s]:
                if not path.exists():
                    path.write_bytes(read_member(session,s,indices[s][key]))
                existing += 1
        print("saved",s,existing,flush=True)
    pd.DataFrame([(p,os,role,feature,i) for p,os,role,k,feature,i in chosen],
                 columns=["person_order","platform","selection","published_feature","feature_row"]).to_csv(
                     cache/"selected.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("cache",type=Path)
    main(ap.parse_args().cache)
