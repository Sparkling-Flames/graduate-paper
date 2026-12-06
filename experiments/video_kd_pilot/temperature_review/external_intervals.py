"""Paired material-group bootstrap, recomputing tied ranks inside every replicate."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def weighted_midranks(values, weights):
    order=np.argsort(values,kind="stable")
    _,starts,inverse=np.unique(values[order],return_index=True,return_inverse=True)
    masses=np.add.reduceat(weights[:,order],starts,axis=1)
    mid=np.cumsum(masses,axis=1)-masses*.5
    return mid[:,inverse][:,np.argsort(order)]


def metrics(g,weights):
    y=g.label.to_numpy().astype(bool)
    p=g.p.to_numpy()
    t=g.teacher.to_numpy()
    w1,w0=weights[:,y].sum(axis=1),weights[:,~y].sum(axis=1)
    tp=weights[:,y&(p>.5)].sum(axis=1)
    tn=weights[:,~y&(p<=.5)].sum(axis=1)
    err=w0+w1-tp-tn
    f1=100*(tp/(2*tp+err)+tn/(2*tn+err))
    positive_ranks=weighted_midranks(p,weights)[:,y]
    auc=((positive_ranks*weights[:,y]).sum(axis=1)-w1*w1/2)/(w1*w0)
    rhos=[]
    for label in [True,False]:
        ix=y==label
        w=weights[:,ix]
        center=w.sum(axis=1,keepdims=True)/2
        a=weighted_midranks(p[ix],w)-center
        b=weighted_midranks(t[ix],w)-center
        denom=np.sqrt((w*a*a).sum(axis=1)*(w*b*b).sum(axis=1))
        rhos.append(np.divide((w*a*b).sum(axis=1),denom,out=np.full(len(w),np.nan),where=denom>0))
    return np.column_stack([np.mean(rhos,axis=0),f1,auc])


def main():
    d=pd.read_csv(HERE/"external_predictions.csv.gz")
    points=pd.read_csv(HERE/"external_means.csv").set_index(["source","method"])
    rows=[]
    for source,part in d.groupby("source"):
        clips=part[["clip","group","label"]].drop_duplicates().sort_values("clip")
        _,idx=np.unique(clips.group,return_inverse=True)
        n=clips.group.nunique()
        raw=np.random.default_rng(1121206).multinomial(n,np.full(n,1/n),2000)
        w=np.vstack([np.ones(n),raw])[:,idx]
        y=clips.label.to_numpy()
        w=w[(w[:,y==1].sum(axis=1)>0)&(w[:,y==0].sum(axis=1)>0)]
        estimates={"kd":[],"shuffled":[]}
        for (_,_,m),g in part.groupby(["fold","seed","method"]):
            if m in ["ce","ls"]:
                continue
            g=g.set_index("clip").loc[clips["clip"]]
            draws=np.concatenate([metrics(g,block) for block in np.array_split(w,10)])
            estimates["kd" if m=="kd" else "shuffled"].append(draws)
        diff=np.mean(estimates["kd"],axis=0)-np.mean(estimates["shuffled"],axis=0)
        for i,metric in enumerate(["rho","f1","auc"]):
            expected=points.loc[(source,"kd"),metric]-points.loc[(source,"shuffled"),metric]
            assert np.isclose(diff[0,i],expected,rtol=0,atol=1e-10)
            valid=diff[1:,i][np.isfinite(diff[1:,i])]
            lo,hi=np.quantile(valid,[.025,.975])
            rows.append(dict(source=source,metric=metric,delta=expected,lo=lo,hi=hi,valid=len(valid)))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"external_intervals.csv",index=False)
    print(out.round(4))

if __name__=="__main__":
    main()
