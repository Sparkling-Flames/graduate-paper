"""Measure transfer from simulated axis clipping to a simultaneous physical accelerometer."""
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
G = 9.80665


def seconds(partition="Protocol"):
    out = []
    starts = {"wrist": 4, "chest": 21, "ankle": 38}
    with ZipFile(ROOT / "data/PAMAP2_Dataset.zip") as archive:
        for file in sorted(n for n in archive.namelist() if f"/{partition}/" in n and n.endswith(".dat")):
            user = int(re.search(r"subject(\d+)", file)[1])
            cols = sorted({0, 1} | {j for b in starts.values() for j in range(b, b+6)})
            d = pd.read_csv(archive.open(file), sep=r"\s+", header=None, usecols=cols)
            d = d.iloc[:len(d)//100*100]
            ts = d[0].to_numpy().reshape(-1,100)
            act = d[1].to_numpy().reshape(-1,100)
            good = (act[:,0] != 0) & (act == act[:,0,None]).all(1)
            dt = np.diff(ts, axis=1)
            good &= (dt.min(1) >= .009) & (dt.max(1) <= .011)
            for site, b in starts.items():
                x = d[list(range(b,b+6))].to_numpy().reshape(-1,100,6) / G
                use = good & np.isfinite(x).all(axis=(1,2))
                v = x[use]
                if not len(v):
                    continue
                scores = [np.linalg.norm(a,axis=2).max(axis=1) for a in
                          (v[:,:,:3], np.clip(v[:,:,:3], -6, 6), v[:,:,3:])]
                out.append(pd.DataFrame(dict(user=user,site=site,time=ts[use,0],activity=act[use,0],
                    high=scores[0],sim=scores[1],physical=scores[2],
                    high_axis_peak=np.abs(v[:,:,:3]).max(axis=(1,2)))))
    return pd.concat(out, ignore_index=True)


def threshold(y,s):
    p,r,t = precision_recall_curve(y,s)
    f = 2*p[:-1]*r[:-1] / np.maximum(1e-10,p[:-1]+r[:-1])
    return t[np.where(f==f.max())[0][-1]]


def stats(y,s,prediction):
    tp = int((y & prediction).sum())
    fp = int((~y & prediction).sum())
    fn = int((y & ~prediction).sum())
    return dict(n=len(y),pos=int(y.sum()),tp=tp,fp=fp,fn=fn,
        ap=average_precision_score(y,s) if y.any() else np.nan,
        f1=2*tp/max(1,2*tp+fp+fn))


def run():
    d=seconds()
    d.to_csv(HERE/"paired_seconds.csv.gz",index=False)
    out=[]
    cuts=[]
    for target in (7,8,9):
        y=d.high>=target
        modes={"direct_sim":(d.sim,d.sim>=target),"direct_physical":(d.physical,d.physical>=target)}
        for source in ("sim","physical"):
            predicted=pd.Series(False,index=d.index)
            for u,rows in d.groupby("user").groups.items():
                train=d.user!=u
                cut=threshold(y[train],d.loc[train,source])
                predicted.loc[rows]=(d.loc[rows,"physical"]>=cut)
                cuts.append((target,u,source,cut))
            modes["learn_"+source]=(d.physical,predicted)
        groups=[("all",d.index),*d.groupby("site").groups.items(),*d.groupby("user").groups.items()]
        for group,rows in groups:
            for method,(s,pred) in modes.items():
                out.append(dict(target_g=target,group=group,method=method,**stats(y.loc[rows],s.loc[rows],pred.loc[rows])))
    scores=pd.DataFrame(out)
    scores.to_csv(HERE/"range_scores.csv",index=False)
    pd.DataFrame(cuts,columns=["target","heldout","calibration","threshold"]).to_csv(HERE/"thresholds.csv",index=False)
    print(scores.query("target_g == 8 and group == 'all'").to_string(index=False))


if __name__=="__main__":
    run()
