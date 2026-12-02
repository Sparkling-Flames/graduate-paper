"""Download the official 10.85 MiB validation ZIP and pinned feature source.

Raw material stays in --cache. No requests dependency, full SHL archive, account,
or manual intervention is needed. Expected SHA256 hashes pin this audit's inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
from zipfile import ZipFile

AUTHOR = "https://raw.githubusercontent.com/dbalabka/shl-activity-recognition-2021/0d2b93c93987a6ccfcc91a6fde26177d8bd07a45/"
FILES = {
    "val.zip": ("http://www.shl-dataset.org/wp-content/uploads/SHLChallenge2021/SHL-2021-Validate_11052021.zip", 11381456,
                "d40feb3ec6c9edaf44b67b3a59a53258eac844b7c0ac7a62abe89cb46a9d9cf7"),
    "wifi.ipynb": (AUTHOR + "notebooks/features_wifi.ipynb", 49030,
                   "6e346661317dfabf74b2313806fd0b735f67df385973ab8384df6b1db162ba14"),
    "prepare.py": (AUTHOR + "shl/prepare.py", 4812,
                   "beddf6cd972f476cdee379f09eb34accd37615a039d39fb5b21d8d560e5fd9f9"),
}


def run(cache):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (url, size, expected) in FILES.items():
        path = cache / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(size + 1)
        digest = hashlib.sha256(data).hexdigest()
        assert len(data) == size and digest == expected, (name, len(data), digest)
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".partial")
            temp.write_bytes(data)
            temp.replace(path)
        manifest.append({"file": name, "url": url, "bytes": len(data), "sha256": digest})
        print(name, len(data), digest, flush=True)
    with ZipFile(cache / "val.zip") as archive:
        assert {"WiFi.txt", "GPS.txt", "Label.txt"}.issubset(archive.namelist())
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    run(parser.parse_args().cache.resolve())
