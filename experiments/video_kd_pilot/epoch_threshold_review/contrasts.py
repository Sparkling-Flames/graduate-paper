"""Uncertainty for default F1 conditional on all fitted rules; paired across the same groups."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def summarize(d):
    rows=[]
    for target,data in d.groupby("target"):
        clips=data[["clip","label","group"]].drop_duplicates().set_index("clip").sort_index()
        assert clips.index.is_unique
        y=clips.label.to_numpy()
        _,ix=np.unique(clips.group,return_inverse=True)
        n=ix.max()+1
        rng=np.random.default_rng(1121309)
        w=rng.multinomial(n,np.ones(n)/n,2000)
        w=w[(w@np.bincount(ix[y==1],minlength=n)>0)&(w@np.bincount(ix[y==0],minlength=n)>0)]
        w=np.vstack([np.ones(n),w])
        values={}
        for (fold,seed,method,rule),g in data.groupby(["fold","seed","method","rule"]):
            p=g.set_index("clip").loc[clips.index].p.to_numpy()
            counts=np.bincount(4*ix+2*y+(p>.5),minlength=n*4).reshape(n,4)
            tn,fp,fn,tp=(w@counts).T
            f1=100*(tp/np.maximum(2*tp+fp+fn,1)+tn/np.maximum(2*tn+fp+fn,1))
            values.setdefault(("shuffled" if method.startswith("shuffle") else method,rule),[]).append(f1)
        means={k:np.mean(v,axis=0) for k,v in values.items()}
        for b in ["ce","ls","shuffled"]:
            deltas={}
            for rule in data.rule.unique():
                deltas[rule]=means["kd",rule]-means[b,rule]
            if "independent" in deltas:
                deltas["change_in_advantage"]=deltas["independent"]-deltas["fixed15"]
            for rule,v in deltas.items():
                lo,hi=np.quantile(v[1:],[.025,.975])
                rows.append(dict(target=target,baseline=b,rule=rule,delta=v[0],low95=lo,high95=hi))
    return rows


if __name__=="__main__":
    files=list((HERE/"fits").glob("*/*/evaluation.csv.gz"))
    assert len(files)==72
    d=pd.concat([pd.read_csv(p).query("target!='val'") for p in files])
    native=pd.read_csv(HERE/"owf_native_predictions.csv.gz").assign(target="owf_native60",rule="fixed20")
    pd.DataFrame(summarize(d)+summarize(native)).to_csv(HERE/"paired_intervals.csv",index=False)
