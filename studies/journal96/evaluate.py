"""Evaluate the frozen recording-opening protocol on a separately maintained input manifest."""
from pathlib import Path
import importlib.util
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "prompt_cycle_20261130/argument/gyro_reference"))
from review_controls import statistics, METHODS, G
from selector import fit_reference


def source():
    cols = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    with ZipFile(ROOT / "data/DAGHAR_standardized_v2.zip") as z:
        with z.open("standardized_view/UCI/train.csv") as f:
            x = pd.read_csv(f, usecols=cols)[cols].to_numpy().reshape(-1,6,60)
    assert len(x) == 2420
    return statistics(x)[:3], np.quantile(fit_reference(x)[1], 0.25)


def stretches(t, x):
    ok = np.isfinite(t) & np.isfinite(x).all(axis=1)
    indices = np.flatnonzero(ok)
    dt = np.diff(t[indices])
    cuts = (np.diff(indices) != 1) | (dt <= 0) | (dt > .150000001)
    return [s for s in np.split(indices, np.flatnonzero(cuts)+1) if len(s)>1]


def opening(r):
    a, g = (np.asarray(r[k], dtype=float) for k in ("acc","gyro"))
    ta, tg = (np.asarray(r["t"] if "t" in r else r[k],dtype=float) for k in ("t_acc","t_gyro"))
    assert a.shape == (len(ta),3) and g.shape == (len(tg),3)
    if len(ta)==0 or len(tg)==0:
        return None, {}, "empty sensor"
    t0 = max(ta[0],tg[0])
    if "t" in r:
        segs = [(s,s) for s in stretches(ta,np.column_stack([a,g]))]
    else:
        if any(np.any(np.diff(t[np.isfinite(t)])<0) for t in (ta,tg)):
            return None, {}, "ambiguous asynchronous clock reset"
        aa,gg = stretches(ta,a),stretches(tg,g)
        segs = ((u,v) for u in aa for v in gg if ta[u[-1]]>=tg[v[0]] and tg[v[-1]]>=ta[u[0]])
    longest = 0.
    for sa,sg in segs:
        start,end = max(ta[sa[0]],tg[sg[0]]), min(ta[sa[-1]],tg[sg[-1]])
        span = end-start
        longest=max(longest,span)
        if span < 95.94:
            continue
        nominal=min(np.median(np.diff(ta[sa])),np.median(np.diff(tg[sg])))
        if span + nominal + 1e-7 < 96 or span + 1e-7 < 95.95:
            continue
        # The last raw point supports the end of its native sampling bin.
        grid = np.arange(9600)/100
        tracks=[]
        for t,v,s in [(ta,a,sa),(tg,g,sg)]:
            valid=s[(t[s]-start<96) & (t[s]>=start)]
            if len(valid)<2:
                raise ValueError("insufficient overlap")
            # Include a left neighbour inside this same continuous stretch for asynchronous starts.
            prior=s[t[s]<start]
            if len(prior):
                valid=np.r_[prior[-1],valid]
            tracks.extend(np.interp(grid,t[valid]-start,v[valid,j]) for j in range(3))
        result=resample_poly(np.stack(tracks),1,5,axis=1,padtype="line").reshape(6,32,60).transpose(1,0,2)
        return result,dict(offset_s=start-t0,start_time_s=start,end_exclusive_s=start+96,span_observed_s=span), "eligible"
    return None,dict(span_observed_s=longest), "no continuous 96 seconds"


def decisions(x, ref, encoding, correct):
    s=statistics(x)[:3]
    subs=np.stack([statistics(chunk)[:3] for chunk in np.split(x,4)])
    log_g=np.log(G)
    d=s-ref
    convert=np.abs(d+log_g)<np.abs(d)
    sub_convert=np.abs(subs-ref+log_g)<np.abs(subs-ref)
    loss=np.abs(d+convert*log_g)
    agree=(sub_convert==convert).sum(axis=0)
    for j,name in enumerate(METHODS[:3]):
        pick="convert" if convert[j] else "keep"
        for policy in ("forced","selective"):
            auto=policy=="forced" or (loss[j]<=np.log(2) and agree[j]==4)
            yield dict(encoding=encoding,method=name,policy=policy,choice=pick if auto else "review",
                       auto=auto,right=bool(auto and pick==correct),wrong=bool(auto and pick!=correct),
                       stat=s[j],source_ref=ref[j],distance=loss[j],agree_subgroups=int(agree[j]))


def evaluate(records, dest):
    ref, cutoff=source()
    inventory, scores=[],[]
    for r in records:
        meta={k:r.get(k) for k in ("record","person","device")}
        x,info,status=opening(r)
        inventory.append(dict(**meta,**info,status=status))
        if x is None:
            continue
        gyro=np.median(fit_reference(x)[1])
        factor=r["native_to_si"]
        assert np.isclose(factor,1) or np.isclose(factor,G)
        for encoding,mult,correct in [("SI",factor,"keep"),("g",factor/G,"convert")]:
            y=x.copy()
            y[:,:3]*=mult
            for row in decisions(y,ref,encoding,correct):
                scores.append(dict(**meta,**row,native=np.isclose(mult,1),low_motion=gyro<=cutoff,gyro_log_rms=gyro))
    dest.mkdir(parents=True,exist_ok=True)
    inv=pd.DataFrame(inventory)
    assert inv.record.is_unique
    inv.to_csv(dest/"recordings.csv",index=False)
    df=pd.DataFrame(scores)
    if df.empty:
        return
    assert len(df)==12*(inv.status=="eligible").sum()
    df.to_csv(dest/"decisions.csv",index=False)
    keys=["method","policy","encoding"]
    subsets={"all":df, "low":df[df.low_motion], "other":df[~df.low_motion]}
    stats=[]
    for label,sub in subsets.items():
        if len(sub):
            stats.append(sub.groupby(keys).agg(batches=("record","size"),automatic=("auto","sum"),wrong=("wrong","sum"),right=("right","sum")).reset_index().assign(stratum=label))
    summary=pd.concat(stats,ignore_index=True)
    summary["review"]=summary.batches-summary.automatic
    summary["coverage"]=summary.automatic/summary.batches
    summary["conditional_error"]=summary.wrong/summary.automatic.replace(0,np.nan)
    summary.to_csv(dest/"summary.csv",index=False)
    print(summary.query("stratum=='all'").to_string(index=False))


if __name__=="__main__":
    adapter=Path(sys.argv[1]).resolve()
    sp=importlib.util.spec_from_file_location("record_adapter",adapter)
    mod=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    evaluate(mod.records(),Path(sys.argv[2]))
