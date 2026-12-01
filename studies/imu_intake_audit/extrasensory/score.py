"""Match raw samples to published features and score one actual encoding per phone."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"imu_validation_dec/slow"))
import run as frozen
from evaluate import G, decisions, stretches


def load(path):
    if not path.exists():
        return np.empty((0,4))
    a = np.loadtxt(path, ndmin=2)
    return a if a.shape[1] == 4 else np.empty((0,4))


def aligned(streams):
    """First 12 s shared by three unimputed streams; use the study's 150 ms gap rule."""
    if any(not len(a) or np.any(np.diff(a[:,0]) < 0) for a in streams):
        return None
    runs = [stretches(a[:,0], a[:,1:]) for a in streams]
    for indices in product(*runs):
        chunks = [a[i] for a,i in zip(streams,indices)]
        start = max(a[0,0] for a in chunks)
        end = min(a[-1,0] for a in chunks)
        dt = min(np.median(np.diff(a[:,0])) for a in chunks)
        if end-start+dt+1e-6 < 12 or end-start < 11.95:
            continue
        grid = np.arange(1200)/100
        return [np.stack([np.interp(grid,a[:,0]-start,a[:,j]) for j in (1,2,3)]) for a in chunks]
    return None


def choice(x,refs,trees):
    for name, v, ref in (("ratio",x,refs[0]),("centered",frozen.centered(x),refs[1])):
        d = next(y for y in decisions(v,ref,"","") if y["method"]=="paired_ratio" and y["policy"]=="forced")
        yield name, d["choice"]=="convert",d["agree_subgroups"],d["distance"]
    feat=frozen.waveform.features(x)
    for i, model in enumerate(trees):
        p=model.predict_proba(frozen.waveform.encode(feat,i,False))[:,1]
        mid=np.median(p)
        agree=np.sum((p>.5)==(mid>.5))
        yield ("acc_tree","dual_tree")[i], mid>.5, agree, -abs(mid-.5)


def main(cache, train):
    frozen.ROOT=train.parent.parent
    refs,trees=frozen.sources()
    rows,scored=[],[]
    for r in pd.read_csv(cache/"selected.csv").itertuples():
        prefix=f"{r.person_order:02}_{r.selection}_"
        acc,grav,gyro=[load(cache/(prefix+s+".dat")) for s in ["raw_acc","proc_gravity","proc_gyro"]]
        norm=np.linalg.norm(acc[:,1:],axis=1)
        raw_mean=float(np.mean(norm))
        ratio=raw_mean/r.published_feature
        factor=1 if r.platform=="iphone" else G
        gnorm=np.median(np.linalg.norm(grav[:,1:],axis=1)) if len(grav) else np.nan
        row=dict(person_order=r.person_order,platform=r.platform,selection=r.selection,
                 raw_mean=raw_mean,published_feature=r.published_feature,raw_over_published=ratio,
                 gravity_median=gnorm,raw_samples=len(acc),gravity_samples=len(grav),gyro_samples=len(gyro))
        lines=aligned([acc,grav,gyro])
        row["common_12s"]=lines is not None
        row["source_ratio_supported"]=np.isclose(ratio,factor,rtol=.05)
        row["gravity_scale_supported"]=bool(np.isfinite(gnorm) and abs(gnorm/factor-1)<.15)
        if lines is not None:
            a,g,w=lines
            row["remove_minus_rms"]=np.sqrt(np.mean((a-g)**2))
            row["remove_plus_rms"]=np.sqrt(np.mean((a+g)**2))
            # Subtraction follows the published physical channel definition in native units.
            x=resample_poly(np.vstack([a-g,w]),1,5,axis=1,padtype="line").reshape(6,4,60).transpose(1,0,2)
            if r.selection=="opening" and row["source_ratio_supported"] and row["gravity_scale_supported"]:
                for method,convert,agree,distance in choice(x,refs,trees):
                    scored.append(dict(person_order=r.person_order,platform=r.platform,
                                       method=method,convert=convert,agree=agree,distance=distance))
        rows.append(row)
    evidence=pd.DataFrame(rows)
    evidence.to_csv(HERE/"raw_evidence.csv",index=False)
    print(evidence.groupby(["selection","platform"]).agg(n=("raw_mean","size"),
          ratio_low=("raw_over_published","min"),ratio_high=("raw_over_published","max"),
          factor_ok=("source_ratio_supported","sum"),gravity_ok=("gravity_scale_supported","sum"),
          aligned=("common_12s","sum")).to_string())
    d=pd.DataFrame(scored)
    if d.empty:
        return
    d["wrong"]=d.convert!=d.platform.eq("iphone")
    people=sorted(d.person_order.unique())
    d["ticket"]=d.person_order.map(dict(zip(people,np.random.default_rng(917).permutation(len(people)))))
    d.sort_values(["method","agree","distance","ticket"],ascending=[True,False,True,True],inplace=True)
    d["automated"]=d.groupby("method").cumcount() < round(len(people)*13/17)
    d.to_csv(HERE/"native_decisions.csv",index=False)
    for sub in [d,d[d.automated]]:
        print(sub.groupby(["method","platform"]).wrong.agg(["sum","count"]).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("uci_training_archive",type=Path)
    args=parser.parse_args()
    main(args.cache,args.uci_training_archive)
