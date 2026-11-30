"""Matched 1D empirical transport baselines and observation-duration diagnosis."""
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import waveform
sys.path.insert(0,str(waveform.J/"har_pmd"))
from queue_analysis import as_count

LOG_G=np.log(9.80665)
METHODS=["paired_ratio","separate_medians","acc_q75","acc_w1","paired_w1"]
FOLDERS={"HAR-PMD":waveform.J/"har_pmd/results","OxIOD":waveform.J/"oxiod_results","RIDI":waveform.J/"ridi_results"}


def sufficient():
    cache=HERE/"window_energy.npz"
    index=HERE/"record_index.csv"
    if not cache.exists():
        signal,meta=waveform.load()
        # Feature columns 0 and 7 are the very same three-axis, 3-second log RMS.
        z={k:v[:,[0,7]] for k,v in signal.items()}
        np.savez_compressed(cache,**z)
        pd.concat([d.assign(dataset=k) for k,d in meta.items()]).to_csv(index,index=False)
    catalog=pd.read_csv(index)
    with np.load(cache) as saved:
        return {k:saved[k] for k in saved.files},catalog


@lru_cache(None)
def quadrature(m,n):
    # Exact weights of constant empirical quantiles on the union of their breakpoints.
    edges=np.unique(np.r_[np.arange(m+1)/m,np.arange(n+1)/n])
    mid=(edges[:-1]+edges[1:])/2
    return (mid*m).astype(int),(mid*n).astype(int),np.diff(edges)


def distance_w1(x,source):
    a,b,w=quadrature(len(x),len(source))
    z=np.sort(x)[a]-source[b]
    return np.array([np.dot(np.abs(z+t),w) for t in (-LOG_G,0,LOG_G)])


def candidates(x,source,ref):
    a,g=x.T
    offsets=np.array([-LOG_G,0,LOG_G])
    stat=np.array([np.median(a-g),np.median(a)-np.median(g),np.quantile(a,.75)])
    flat=np.abs(stat[:,None]-ref[:,None]+offsets)
    return np.vstack([flat,distance_w1(a,source[0]),distance_w1(a-g,source[1])])


def evaluate():
    t0=perf_counter()
    data,meta=sufficient()
    source=data.pop("UCI")
    assert source.shape==(2420,2) and np.isfinite(source).all()
    a,g=source.T
    ref=np.array([np.median(a-g),np.median(a)-np.median(g),np.quantile(a,.75)])
    src=np.stack([np.sort(a),np.sort(a-g)])
    # Independently verify the exact integration for all subgroup/record sizes against SciPy.
    for k in [2,4,8,16,32]:
        x=source[:k,0]
        assert np.allclose(distance_w1(x,src[0]),[wasserstein_distance(x+s,src[0]) for s in (-LOG_G,0,LOG_G)])
    rows=[]
    for dataset,windows in data.items():
        windows=windows.reshape(-1,32,2)
        records=meta.loc[meta.dataset==dataset,"record"].tolist()
        assert len(records)==len(windows)
        for rec,x in zip(records,windows):
            for sec in (24,48,96):
                block=x[:sec//3]
                whole=candidates(block,src,ref)
                subs=np.stack([candidates(chunk,src,ref) for chunk in np.split(block,4)])
                for i,enc in [(0,"g"),(1,"SI")]:
                    convert=whole[:,i+1]<whole[:,i]
                    agree=((subs[:,:,i+1]<subs[:,:,i])==convert).sum(0)
                    loss=whole[np.arange(len(METHODS)),i+convert.astype(int)]
                    for j,m in enumerate(METHODS):
                        rows.append((dataset,rec,sec,enc,m,bool(convert[j]),int(agree[j]),loss[j],whole[j,i],whole[j,i+1]))
    d=pd.DataFrame(rows,columns=["dataset","record","seconds","encoding","method","convert","agree","distance","keep_loss","convert_loss"])
    d["wrong"]=d.convert.ne(d.encoding.eq("g"))
    batches=[]
    for dataset,f in FOLDERS.items():
        raw=pd.read_csv(f/"decisions.csv")
        old=raw[raw.policy.eq("forced")][["record","encoding","method","choice","distance","agree_subgroups","low_motion"]]
        keys=["record","encoding","method"]
        merged=d[d.dataset.eq(dataset)&d.seconds.eq(96)&d.method.isin(METHODS[:3])].merge(old,on=keys,validate="one_to_one",suffixes=("","_old"))
        assert len(merged)==len(old) and merged.convert.eq(merged.choice.eq("convert")).all()
        assert merged.agree.eq(merged.agree_subgroups).all() and np.allclose(merged.distance,merged.distance_old,atol=1e-12)
        catalog=raw[["record","person","low_motion"]].drop_duplicates()
        assert catalog.record.is_unique
        batch=d[d.dataset.eq(dataset)].merge(catalog,on="record",validate="many_to_one")
        ticket=batch[["record","encoding"]].drop_duplicates().sort_values(["record","encoding"]).copy()
        ticket["ticket"]=np.random.default_rng(917).permutation(len(ticket))
        batch=batch.merge(ticket,on=["record","encoding"],validate="many_to_one").sort_values(["seconds","method","agree","distance","ticket"],ascending=[True,True,False,True,True])
        batch["rank"]=batch.groupby(["seconds","method"]).cumcount()+1
        batch["selected"]=batch["rank"]<=as_count(Fraction(13,17),len(ticket))
        batches.append(batch)
    d=pd.concat(batches,ignore_index=True)
    d.to_csv(HERE/"results.csv.gz",index=False)
    tables=[]
    for budget,selected in [("primary",d.selected),("forced",np.repeat(True,len(d)))]:
        t=d.assign(auto=selected,err=selected & d.wrong)
        groups=["dataset","seconds","method","encoding"]
        for level,g in [("all",t),("low",t[t.low_motion]),("other",t[~t.low_motion])]:
            out=g.groupby(groups).agg(submitted=("record","size"),auto=("auto","sum"),wrong=("err","sum")).reset_index()
            tables.append(out.assign(budget=budget,motion=level))
    scores=pd.concat(tables,ignore_index=True)
    scores.to_csv(HERE/"scores.csv",index=False)
    print(scores.query("budget=='primary' and seconds==96 and motion=='all'").pivot(index=["dataset","method"],columns="encoding",values="wrong"))
    print("Analysis seconds:",round(perf_counter()-t0,1))


if __name__=="__main__":
    evaluate()
