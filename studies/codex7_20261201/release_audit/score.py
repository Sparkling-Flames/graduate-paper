"""Freeze sensor decisions without metadata; only then join file-level unit evidence."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from fetch import CACHE, HERE

sys.path.insert(0,str(HERE.parent/"downstream"))
import run as prior
from evaluate import opening, stretches, source
from review_controls import statistics


def segment(v, seconds):
    t, x = v[:,0], v[:,1:7]
    if seconds == 96:
        return opening(dict(t=t,acc=x[:,:3],gyro=x[:,3:]))[0]
    for ids in stretches(t,x):
        elapsed = t[ids]-t[ids[0]]
        if elapsed[-1]+np.median(np.diff(elapsed))+1e-7 < seconds or elapsed[-1]<seconds-.05:
            continue
        ids=ids[elapsed<seconds]
        grid=np.arange(seconds*100)/100
        tracks=np.stack([np.interp(grid,t[ids]-t[ids[0]],axis[ids]) for axis in x.T])
        return resample_poly(tracks,1,5,axis=1,padtype="line").reshape(6,-1,60).transpose(1,0,2)
    return None


def score(x,ref,trees):
    delta=statistics(x)[:3]-ref
    rule=(np.abs(delta+np.log(prior.G))<np.abs(delta))
    v=prior.waveform.features(x)
    learned=[np.median(tree.predict_proba(prior.waveform.encode(v,i,False))[:,1])>.5
             for i,tree in enumerate(trees)]
    return dict(zip(("paired","separate","q75","acc","dual"),[*rule,*learned]))


def main():
    roster=pd.read_csv(HERE/"source_files.csv")
    ref,_=source()
    models=prior.frozen_models()
    results, truth=[],[]
    for blob in roster.query("status=='ok'").blob.unique():
        v=np.load(CACHE/(blob+".npz"))["v"]
        norm=np.nanmedian(np.linalg.norm(v[:,7:10],axis=1))
        truth.append((blob,norm,"g" if abs(norm-1)<=.1 else "SI" if abs(norm/prior.G-1)<=.1 else "unknown"))
        for seconds in (96,24):
            x=segment(v[:,:7],seconds)
            if x is not None:
                results.append(dict(blob=blob,seconds=seconds,**score(x,ref,models)))
    predictions=pd.DataFrame(results)
    predictions.to_csv(HERE/"signal_only.csv",index=False)
    key=roster.merge(pd.DataFrame(truth,columns=["blob","gravity_norm","gravity_unit"]),on="blob",how="left")
    flag=key.standardisation.astype(str).str.lower().map({"true":"SI","false":"g","1":"SI","0":"g"})
    key["metadata_unit"]=flag
    key["confirmed"]=flag.eq(key.gravity_unit)
    key.to_csv(HERE/"evidence.csv",index=False)
    q=key.merge(predictions,on="blob")
    q.to_csv(HERE/"scored.csv",index=False)
    unique=q.drop_duplicates(["blob","seconds"])
    tidy=unique.melt(id_vars=["repo","blob","seconds","confirmed","gravity_unit"],value_vars=["paired","separate","q75","acc","dual"],var_name="method",value_name="convert")
    tidy=tidy[tidy.gravity_unit.isin(["SI","g"])].copy()
    tidy["error"]=tidy.convert.astype(bool)!=tidy.gravity_unit.eq("g")
    counts=tidy.groupby(["seconds","confirmed","repo","gravity_unit","method"]).error.agg(["sum","size"])
    counts.to_csv(HERE/"scores.csv")
    print(counts.xs("dual",level="method").to_string())


if __name__=="__main__":
    main()
