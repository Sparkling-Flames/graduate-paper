"""Retrieve official CMU-MMAC forearms and camera timestamps via verified ZIP ranges."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from urllib.parse import urljoin
from zipfile import ZipFile
import zlib
import requests

ANNOTATIONS = "https://www.cs.cmu.edu/~espriggs/cmu-mmac/annotations/"
INDEX = "http://kitchen.cs.cmu.edu/main.php?recipefilter=Brownie"


def get(url, **kwargs):
    response = requests.get(url, timeout=(20, 90), **kwargs)
    response.raise_for_status()
    return response


def entries(url):
    response = get(url, headers={"Range": "bytes=-131072"}, stream=True)
    if response.status_code != 206:
        response.close()
        raise RuntimeError(f"Range unsupported: {url}")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"])
    assert match
    start, end, size = map(int, match.groups())
    tail = response.content
    assert len(tail) == end - start + 1
    # Python accounts for a truncated archive prefix; restore absolute offsets.
    with ZipFile(io.BytesIO(tail)) as archive:
        info = archive.infolist()
    result = []
    for item in info:
        result.append(dict(name=item.filename, offset=item.header_offset + start,
                           size=item.file_size, compressed=item.compress_size,
                           method=item.compress_type, crc=item.CRC))
    return size, result


def member(url, item):
    start = item["offset"]
    end = start + 30 + len(item["name"].encode()) + 65536 + item["compressed"] - 1
    response = get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True)
    if response.status_code != 206:
        response.close()
        raise RuntimeError(f"Range unsupported: {url}")
    assert response.headers["Content-Range"].startswith(f"bytes {start}-")
    raw = response.content
    assert raw[:4] == b"PK\x03\x04"
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    assert raw[30:30 + name_len].decode() == item["name"]
    payload = raw[30 + name_len + extra_len:30 + name_len + extra_len + item["compressed"]]
    data = zlib.decompress(payload, -15) if item["method"] == 8 else payload
    assert item["method"] in (0, 8)
    assert len(data) == item["size"]
    assert zlib.crc32(data) == item["crc"]
    return data


def fetch_person(person, links, root):
    out = root / person
    out.mkdir(exist_ok=True)
    manifest = {"person": person, "sources": []}
    for modality in ("3DMGX1", "Video"):
        url = links[person][modality]
        size, listing = entries(url)
        if modality == "Video":
            selected = [x for x in listing if re.search(r"STime7150991-time-(?:synch|presynch)\.txt$", x["name"])]
            assert len(selected) == 1, (person, listing)
        else:
            selected = []
            for sensor in ("2794", "3337"):
                candidates = [x for x in listing if Path(x["name"]).name.startswith(sensor + "_") and x["name"].endswith(".txt")]
                candidates.sort(key=lambda x: ("-synch.txt" not in x["name"], x["name"]))
                assert candidates, (person, sensor, listing)
                selected.append(candidates[0])
        for item in selected:
            path = out / Path(item["name"]).name
            if not path.exists():
                path.write_bytes(member(url, item))
            data = path.read_bytes()
            assert len(data) == item["size"] and zlib.crc32(data) == item["crc"]
            manifest["sources"].append(dict(url=url, archive_bytes=size, **item,
                                            sha256=hashlib.sha256(data).hexdigest()))
        manifest[modality + "_inventory"] = listing
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return person, [(x["name"], x["size"]) for x in manifest["sources"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    a = get(ANNOTATIONS).text
    h = get(INDEX).text
    (root / "annotations.html").write_text(a)
    (root / "index.html").write_text(h)
    people = sorted(set(re.findall(r"files/(S\d+)_Brownie\.zip", a)))
    links = {}
    for relative in re.findall(r'href=["\']([^"\']+)["\']', h):
        m = re.search(r"(S\d+)_Brownie_(Video|3DMGX1)\.zip$", relative)
        if m:
            person, modality = m.groups()
            links.setdefault(person, {})[modality] = urljoin(INDEX, relative)
    included = [p for p in people if set(links.get(p, {})) >= {"Video", "3DMGX1"}]
    selection = {"annotation_people": people, "listed_sensor_and_video_people": included,
                 "not_listed": [p for p in people if p not in included]}
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    print(selection, flush=True)
    for person in people:
        f = root / f"{person}_Brownie.zip"
        if not f.exists():
            f.write_bytes(get(ANNOTATIONS + "files/" + f.name).content)
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(fetch_person, p, links, root): p for p in included}
        for future in as_completed(jobs):
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failure = {"person": jobs[future], "error": repr(error)}
                failures.append(failure)
                print(failure, flush=True)
    (root / "fetch_failures.json").write_text(json.dumps(failures, indent=2))


if __name__ == "__main__":
    main()
