"""Read original gravity-removed iPhone data from the raw-only OxIOD mirror."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"data/OxIOD_raw"


def read_iphone(path):
    with path.open("rb") as f:
        line=f.readline().decode("utf8").strip().lower()
    has_header=line.startswith("timestamp")
    if has_header:
        fields=line.split(",")
        assert fields[4:7]==[f"rotation_rate_{a}(radians/s)" for a in "xyz"]
        assert fields[10:13]==[f"user_acc_{a}(g)" for a in "xyz"]
    data=pd.read_csv(path,header=0 if has_header else None,usecols=list(range(13)),dtype=np.float64)
    return data.to_numpy()


def identify(name):
    group,detail=name.split("/")[:2]
    if group in ("handheld","handbag","pocket","running","slow walking","trolley"):
        return "user1","iPhone 7 Plus"
    if group=="multi users":
        return detail,"iPhone 7 Plus"
    if group=="multi devices":
        return None,detail
    return None,None


def audit():
    inventory=[]
    reference={}
    for row in csv.DictReader((HERE/"archive_records.csv").open(encoding="utf-8")):
        name=row["path"]
        path=DATA/name
        assert path.stat().st_size==int(row["bytes"])
        if "nexus 5/" in name:
            sensors=pd.read_csv(path,header=None,usecols=[1]).iloc[:,0].value_counts().to_dict()
            assert 10 not in sensors, (name,sensors)
            inventory.append(dict(record=name,status="no_native_linear_acceleration",schema=str(sorted(sensors))))
            continue
        x=read_iphone(path)
        t=x[:,0]
        g=np.linalg.norm(x[:,7:10],axis=1)
        gyro=x[:,4:7]
        acc=x[:,10:13]
        valid=np.isfinite(t) & np.isfinite(g)
        med=np.median(g[valid])
        if not .97<med<1.03:
            raise ValueError(f"Gravity contradicts G data dictionary {name} {med}")
        key=(float(t[0]),float(t[-1]),len(t))
        status="native_G";other=""
        if key in reference:
            prior=read_iphone(DATA/reference[key])
            if np.array_equal(x,prior,equal_nan=True):
                status,other="duplicate_record",reference[key]
        if status=="native_G":
            reference[key]=name
        inventory.append(dict(record=name,status=status,duplicate_of=other,schema="CoreMotion",
                    n=len(t),first_unix=t[0],last_unix=t[-1],duration_s=t[-1]-t[0],
                    median_dt_s=np.median(np.diff(t)),repeated_or_reversed=int((np.diff(t)<=0).sum()),
                    gaps_above_150ms=int((np.diff(t)>.15).sum()),gravity_median_g=med,
                    invalid_axes=int((~(np.isfinite(gyro).all(1)&np.isfinite(acc).all(1))).sum())))
    manifest=pd.DataFrame(inventory)
    manifest.to_csv(HERE/"raw_clock_inventory.csv",index=False)
    print(manifest.status.value_counts().to_string(),flush=True)


def records():
    d=pd.read_csv(HERE/"raw_clock_inventory.csv")
    for r in d[d.status.eq("native_G")].itertuples():
        x=read_iphone(DATA/r.record)
        p,device=identify(r.record)
        yield {"record":r.record,"person":p,"device":device,"t":x[:,0]-x[0,0],
               "acc":x[:,10:13],"gyro":x[:,4:7],"native_to_si":9.80665}


if __name__=="__main__":
    audit()
