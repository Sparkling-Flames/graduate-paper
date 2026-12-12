"""Exhaust every discrete phase; each annotated bout counts once per phase."""
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"data"


def records(with_signal=False):
    with ZipFile(DATA/"HAPT_source.zip") as z:
        bounds=np.loadtxt(z.open("RawData/labels.txt"),dtype=int)
        for acc in sorted(n for n in z.namelist() if n.startswith("RawData/acc_")):
            rec,person=map(int,re.search(r"exp(\d+)_user(\d+)",acc).groups())
            with z.open(acc) as f:
                if with_signal:
                    x=np.loadtxt(f)
                    size=len(x)
                else:
                    size=sum(1 for _ in f)
                    x=None
            if with_signal:
                with z.open(acc.replace("acc_exp","gyro_exp")) as f:
                    x=np.column_stack([x,np.loadtxt(f)])
            y=np.zeros(size,dtype=int)
            for _,u,c,a,b in bounds[bounds[:,0]==rec]:
                assert u==person and a>=1 and b<=size and not np.any(y[a-1:b])
                y[a-1:b]=c
            yield "HAPT",person,str(rec),50,y,x
    chan=[f"back_{s}_{axis}" for s in ("acc","gyro") for axis in "xyz"]
    cols=["subjectID","sessionID","taskID","timestamp","activity"]
    d=pd.read_csv(DATA/"FoG_STAR_17838806.csv",usecols=cols+(chan if with_signal else []))
    for (user,session),g in d.groupby(["subjectID","sessionID"],sort=False):
        ts=g.timestamp.to_numpy()
        task=g.taskID.to_numpy()
        y=g.activity.fillna(0).astype(int).to_numpy()
        cuts=np.r_[0,np.flatnonzero((np.diff(ts)<=0)|(np.diff(ts)>1.5/60)|(task[1:]!=task[:-1]))+1,len(g)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            x=g.iloc[a:b][chan].to_numpy() if with_signal else None
            yield "FoG-STAR",int(user),f"{session}-{task[a]}-{a}",60,y[a:b],x


def targets(dataset):
    return np.arange(7,13) if dataset=="HAPT" else np.array([4,5])


def counts(y,width):
    prefix=np.vstack([np.zeros(y.max()+1,dtype=int),np.cumsum(y[:,None]==np.arange(y.max()+1),axis=0)])
    return prefix[width:]-prefix[:-width]


def phase_hits(indices,width):
    return np.unique(indices%width).size/width


def visibility():
    out=[]
    for ds,user,rec,hz,y,_ in records():
        ids=targets(ds)
        boundaries=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
        for secs in [1,1.5,3]:
            width=int(secs*hz)
            if len(y)<width:
                continue
            hist=counts(y,width)
            for a,b in zip(boundaries[:-1],boundaries[1:]):
                c=y[a]
                if c not in ids or a==0 or b==len(y):
                    continue
                starts=np.arange(max(0,a-width+1),min(len(y)-width,b-1)+1)
                h=hist[starts]
                exact=starts[h.argmax(1)==c]
                tie=starts[h[:,c]==h.max(1)]
                known=starts[h[:,1:].argmax(1)+1==c]
                out.append((ds,user,rec,c,a,b,secs,(b-a)/hz,a>=width and len(y)-b>=width,
                    phase_hits(exact,width),phase_hits(tie,width),phase_hits(known,width),
                    phase_hits(starts,width),bool(np.any(exact%width==0))))
    return pd.DataFrame(out,columns=["dataset","person","record","native_class","start","stop","window_s","duration_s","interior",
                        "coverage","tie_favours_event","ignore_unknown","any_overlap","phase_zero"])


if __name__=="__main__":
    result=visibility()
    result.to_csv(HERE/"event_visibility.csv.gz",index=False)
    print(result.groupby(["dataset","window_s"]).coverage.agg(["count","mean",lambda z:(z==0).sum()]))
