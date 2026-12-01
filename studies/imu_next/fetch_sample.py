"""Fetch original acceleration and MFCC members for the preselected replay cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import local

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"imu_intake_audit/extrasensory"))
from samples import directory, read_member


def session():
    s=requests.Session()
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.8,
             status_forcelist=[429,500,502,503,504])))
    return s


def run(cache,index_only):
    dest=cache/"attoumi_raw"
    dest.mkdir(exist_ok=True)
    for sensor, suffix in [("audio","audio"),("raw_acc","acc")]:
        with session() as s:
            index=directory(s,cache,sensor)
        print(sensor,"indexed",len(index),flush=True)
        if index_only:
            continue
        rows=pd.read_csv(cache/"attoumi_sample.csv")
        assert not rows.duplicated(["uid","timestamp"]).any()
        worker=local()
        def fetch(row):
            entry=index.get((row.uid,int(row.timestamp)))
            if entry is None:
                return False
            target=dest/f"{row.person:02}_{int(row.timestamp)}_{suffix}.dat"
            if not target.exists() or target.stat().st_size!=entry.file_size:
                if not hasattr(worker,"s"):
                    worker.s=session()
                value=read_member(worker.s,sensor,entry)
                tmp=target.with_suffix(".partial")
                tmp.write_bytes(value)
                tmp.replace(target)
            return True
        with ThreadPoolExecutor(max_workers=6) as pool:
            counts=list(pool.map(fetch,rows.itertuples(index=False)))
        print(sensor,"available",sum(counts),"of",len(rows),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("cache",type=Path)
    ap.add_argument("--index-only",action="store_true")
    args=ap.parse_args()
    run(args.cache,args.index_only)
