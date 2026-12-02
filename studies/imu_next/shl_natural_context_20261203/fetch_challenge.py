"""Fetch the official 2021 validation ZIP and the two pinned public source texts to a private cache."""
from pathlib import Path
import sys
from zipfile import ZipFile

import requests

BASE="https://raw.githubusercontent.com/dbalabka/shl-activity-recognition-2021/0d2b93c93987a6ccfcc91a6fde26177d8bd07a45/"
FILES={"val.zip":"http://www.shl-dataset.org/wp-content/uploads/SHLChallenge2021/SHL-2021-Validate_11052021.zip",
       "wifi.ipynb":BASE+"notebooks/features_wifi.ipynb","prepare.py":BASE+"shl/prepare.py"}


def fetch(cache):
    cache.mkdir(parents=True,exist_ok=True)
    for name,url in FILES.items():
        dest=cache/name
        if dest.exists():continue
        r=requests.get(url,timeout=90);r.raise_for_status()
        temp=dest.with_suffix(dest.suffix+".partial")
        temp.write_bytes(r.content)
        if name=="val.zip":
            with ZipFile(temp) as z:
                assert {"Label.txt","WiFi.txt","GPS.txt"}.issubset(z.namelist())
        temp.replace(dest)


if __name__=="__main__":fetch(Path(sys.argv[1]))

