"""Read only anonymous participant trial CSVs; persist duration/quality summaries only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from time import sleep
import re
import threading

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
REPO = "AZI350/Smartphone-IMU-Three-Positions-Dataset"
COMMIT = "348768b8034ccd7d01d696cd62cc1d673a34a186"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
thread = threading.local()
NAMES = ["motionUserAcceleration", "motionRotationRate", "motionGravity", "accelerometerAcceleration", "gyroRotation"]
COLS = ["elapsedMillis"] + [f"{kind}{axis}" for kind in NAMES for axis in "XYZ"]


def read_url(url):
    if not hasattr(thread, "session"):
        thread.session = requests.Session()
    for attempt in range(5):
        try:
            response = thread.session.get(url, timeout=(12, 35))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 4:
                raise
            sleep(2 ** attempt)


def scan(entry):
    path, size = entry
    b = read_url(BASE + quote(path)).content
    if len(b) != size:
        raise ValueError(f"Bad size for {path}")
    d = pd.read_csv(BytesIO(b),usecols=COLS)
    t=d.elapsedMillis.to_numpy(float)/1000
    acc,gyro,gravity,total,raw_gyro=[d[[k+a for a in "XYZ"]].to_numpy(float) for k in NAMES]
    valid=np.isfinite(t)&np.isfinite(acc).all(1)&np.isfinite(gyro).all(1)
    idx=np.flatnonzero(valid)
    eligible=False
    longest=0.
    if len(idx):
        delta=np.diff(t[idx])
        segments=np.split(idx,np.flatnonzero((np.diff(idx)!=1)|(delta<=0)|(delta>.150000001))+1)
        for s in segments:
            if len(s)<2:
                continue
            span=t[s[-1]]-t[s[0]]
            dt=np.median(np.diff(t[s]))
            longest=max(longest,span)
            eligible |= span+dt+1e-7>=96 and span+1e-7>=95.95
    def med_norm(x):
        x=x[np.isfinite(x).all(1)]
        return np.median(np.linalg.norm(x,axis=1)) if len(x) else np.nan
    parts=path.split("/")
    return dict(record=path,person=parts[0],position="/".join(parts[1:-2]),activity=parts[-2],rows=len(t),
                valid_rows=int(valid.sum()),elapsed_span_s=float(np.nanmax(t)-np.nanmin(t)),
                longest_contiguous_s=longest,eligible_96=bool(eligible),median_step_ms=float(np.nanmedian(np.diff(t))*1000),
                nonpositive_steps=int(np.sum(np.diff(t)<=0)),gap_over_150ms=int(np.sum(np.diff(t)>.150000001)),
                gravity_median_norm=med_norm(gravity),total_accel_median_norm=med_norm(total),
                motion_gyro_minus_raw_median_norm=med_norm(gyro-raw_gyro))


def main():
    tree=read_url(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1").json()
    assert not tree["truncated"]
    trials=[(e["path"],e["size"]) for e in tree["tree"] if e["type"]=="blob"
            and re.fullmatch(r"participant_[0-9]+/(?:[^/]+/)+trial_[0-9]+[.]csv",e["path"])]
    public_csv=[e for e in tree["tree"] if e["type"]=="blob" and re.match(r"participant_[0-9]+/",e["path"],re.I) and e["path"].lower().endswith(".csv")]
    if len(trials)!=len(public_csv):
        raise ValueError(f"Unmatched anonymous trial CSVs: matched {len(trials)}/{len(public_csv)}")
    path=HERE/"trial_inventory.csv"
    done=pd.read_csv(path).to_dict("records") if path.exists() else []
    keys={r["record"] for r in done}
    pending=[t for t in trials if t[0] not in keys]
    def save():
        pd.DataFrame(done).sort_values("record").to_csv(path,index=False)
    print("trial files",len(trials),"bytes",sum(n for _,n in trials),"remaining",len(pending),flush=True)
    errors=[]
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs={pool.submit(scan,t):t[0] for t in pending}
        for f in as_completed(jobs):
            try:
                done.append(f.result())
            except Exception as err:
                errors.append((jobs[f],str(err)))
                continue
            if len(done)%50==0:
                save()
                print("processed",len(done),flush=True)
    if done:
        save()
    if errors:
        raise RuntimeError(f"{len(errors)} failed reads including {errors[:2]}; rerun to resume")
    result=pd.DataFrame(done)
    assert len(result)==len(public_csv) and result.person.nunique()==36
    by_act=result.groupby("activity").agg(trials=("record","size"),people=("person","nunique"),min_span=("elapsed_span_s","min"),
                                         median_span=("elapsed_span_s","median"),max_span=("elapsed_span_s","max"),eligible=("eligible_96","sum"))
    by_act.to_csv(HERE/"by_activity.csv")
    print(by_act.to_string(),flush=True)


if __name__=="__main__":
    main()
