"""Fetch every unsynchronized IMU recording in a pinned public OxIOD copy."""
from pathlib import Path
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DEST=ROOT/"data/OxIOD_raw"
REPO="Deuschmann/IMU-Location"
REV="38fc997ce22e59cfabb7b4394db1cbaded414bda"


def fetch(row):
    rel=row["path"]
    target=DEST/rel
    if target.exists() and target.stat().st_size==row["bytes"]:
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    url=f"https://raw.githubusercontent.com/{REPO}/{REV}/"+quote("Dataset/"+rel)
    for attempt in range(4):
        try:
            part=target.with_suffix(".part")
            with requests.get(url,stream=True,timeout=80) as response:
                response.raise_for_status()
                with part.open("wb") as f:
                    for chunk in response.iter_content(256*1024):
                        f.write(chunk)
            if part.stat().st_size!=row["bytes"]:
                raise IOError(f"Size mismatch for {rel}")
            part.replace(target)
            return
        except (requests.RequestException,IOError):
            if attempt==3:
                raise
            time.sleep(attempt+1)


def main():
    tree=requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1",timeout=25).json()
    assert not tree["truncated"] and tree["sha"]==REV
    files=[{"path":p["path"][8:],"bytes":p["size"]} for p in tree["tree"]
           if p["type"]=="blob" and p["path"].startswith("Dataset/") and re.search(r"/raw/imu[^/]*\.csv$",p["path"],re.I)]
    extras=[{"path":p["path"][8:],"bytes":p["size"]} for p in tree["tree"]
            if p["path"] in {"Dataset/ReadMe.txt","Dataset/total.xlsx"}]
    with (HERE/"archive_records.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["path","bytes"]);w.writeheader();w.writerows(files)
    print("Raw inventory",len(files),sum(v["bytes"] for v in files),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for j,_ in enumerate(pool.map(fetch,extras+files),1):
            if j%25==0 or j==len(files)+len(extras):
                print("Retrieved",j,flush=True)


if __name__=="__main__":
    main()
