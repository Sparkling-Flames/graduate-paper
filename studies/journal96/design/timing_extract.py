"""Equal physical windows, HHAR phones. No calendar, position or labels enter features."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/HHAR_activity.zip"
LABELS = ["bike", "sit", "stand", "walk", "stairsup", "stairsdown"]
DTYPE = np.dtype([("t","i8"),("a","i8"),("v","f4",(3,)),("y","i1")])
SEC = 1_000_000_000


def clock_features(ns):
    ms = np.diff(ns) / 1e6
    q = np.quantile(ms,[0,.1,.25,.5,.75,.9,.99,1])
    return np.r_[q, ms.mean(), ms.std(), np.mean(ms==0), np.mean(ms>20), np.mean(ms>50), np.abs(np.diff(ms)).mean()]


def signal_features(group, start):
    t, ix = np.unique(group["t"]-start, return_index=True)
    grid = np.arange(60)*50_000_000 + 25_000_000
    x = np.stack([np.interp(grid,t,group["v"][ix,j]) for j in range(3)])
    x = np.vstack([x,np.linalg.norm(x,axis=0)])
    spec = np.abs(np.fft.rfft((x-x.mean(1,keepdims=True))*np.hanning(60)))**2
    hz = np.fft.rfftfreq(60, d=.05)
    return np.concatenate([x.mean(1), x.std(1), np.ptp(x,axis=1), np.abs(np.diff(x)).mean(1),
                           *np.quantile(x,[.1,.25,.5,.75,.9],axis=1),
                           *[np.log1p(spec[:,(hz>=lo)&(hz<hi)].sum(1)) for lo,hi in [(0,1),(1,3),(3,6),(6,10.1)]]])


def main():
    output,counts=[],[]
    model = {}
    with TemporaryDirectory() as temp, ZipFile(DATA) as z:
        tmp=Path(temp)
        cols=["Creation_Time","Arrival_Time","User","Device","Model","gt","x","y","z"]
        with z.open("Activity recognition exp/Phones_accelerometer.csv") as f:
            for chunk in pd.read_csv(f,usecols=cols,chunksize=280000):
                chunk["label_id"]=pd.Categorical(chunk["gt"], categories=LABELS).codes
                for (u,d,m),p in chunk.groupby(["User","Device","Model"],sort=False):
                    model[u,d]=m
                    a=np.empty(len(p),dtype=DTYPE)
                    a["t"],a["a"],a["v"],a["y"]=p.Creation_Time,p.Arrival_Time,p[["x","y","z"]],p.label_id
                    with (tmp/f"{u}_{d}.bin").open("ab") as out:
                        a.tofile(out)
        for (u,d),m in sorted(model.items()):
            a=np.fromfile(tmp/f"{u}_{d}.bin",dtype=DTYPE)
            a=a[np.argsort(a["t"],kind="stable")]
            candidates=defaultdict(list)
            n_seen=n_mixed=n_short=0
            for t_start,t_end in zip(np.r_[0,np.flatnonzero(np.diff(a["t"])>150_000_000)+1],np.r_[np.flatnonzero(np.diff(a["t"])>150_000_000)+1,len(a)]):
                origin=a["t"][t_start]
                ids=(a["t"][t_start:t_end]-origin)//(3*SEC)
                breaks=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]+t_start
                for l,r in zip(breaks[:-1],breaks[1:]):
                    n_seen+=1
                    if r-l<4 or a["t"][r-1]-a["t"][l]<2_800_000_000:
                        n_short+=1
                        continue
                    y=a["y"][l]
                    if y<0 or not np.all(a["y"][l:r]==y):
                        n_mixed+=1
                        continue
                    start=origin+((a["t"][l]-origin)//(3*SEC))*(3*SEC)
                    candidates[y].append((l,r,start))
            for y,segs in candidates.items():
                ids=np.rint(np.linspace(0,len(segs)-1,min(12,len(segs)))).astype(int)
                for idx in ids:
                    l,r,start=segs[idx]
                    w=a[l:r]
                    row={"user":u,"device":d,"model":m,"truth":LABELS[y],"start_ns":start,"n":len(w)}
                    ca=clock_features(w["t"])
                    ar=clock_features(np.sort(w["a"])*1_000_000)
                    sig=signal_features(w,start)
                    for prefix,arr in [("creation",ca),("arrival",ar),("imu",sig)]:
                        row.update({f"{prefix}_{j}":v for j,v in enumerate(arr)})
                    output.append(row)
            counts.append((u,d,m,len(a),n_seen,n_short,n_mixed,sum(map(len,candidates.values()))))
    pd.DataFrame(output).to_csv(HERE/"features.csv.gz",index=False)
    pd.DataFrame(counts,columns=["user","device","model","rows","candidate_bins","short","mixed_or_null","valid"]).to_csv(HERE/"coverage.csv",index=False)
    print("windows",len(output),"users",len(set(d["user"] for d in output)),flush=True)


if __name__=="__main__":
    main()
