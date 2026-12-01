"""Fixed UCI unit rules on independently labelled optical/IMU motion trials."""
from pathlib import Path
from zipfile import ZipFile
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"studies/codex7_20261201"))
import waveform
from evaluate import G, decisions, stretches
from review_controls import statistics
sys.path.insert(0,str(ROOT/"studies/journal96/oxiod"))
from records import read_iphone

SECONDS = (12,24,96)
BUDGETS = (("paper",13/17),("90%",.90),("95%",.95),("all",1.))


def centered(x):
    out=x.copy()
    out[:,:3]-=out[:,:3].mean(-1,keepdims=True)
    return out


def sources():
    cols=[f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
    with ZipFile(ROOT/"data/DAGHAR_standardized_v2.zip") as z:
        with z.open("standardized_view/UCI/train.csv") as f:
            x=pd.read_csv(f,usecols=cols)[cols].to_numpy().reshape(-1,6,60)
    assert len(x)==2420
    refs=[statistics(v)[:3] for v in (x,centered(x))]
    assert np.allclose([r[0] for r in refs],[1.3772540103365705,1.3733642313349705],rtol=0,atol=1e-10)
    features=waveform.features(x)
    return refs,[waveform.fit([features], dual) for dual in (False,True)]


def broad(paths):
    for path in paths:
        name=path.stem
        mode=next(m for m in ("translation","rotation","combined") if m in name)
        with h5py.File(path) as f:
            a,g,q,p,m=[f[k][:] for k in ("imu_acc","imu_gyr","opt_quat","opt_pos","movement")]
            fs=float(f.attrs["sampling_rate"])
        assert np.isclose(fs,2000/7)
        ok=np.isfinite(np.column_stack([a,g,q,p])).all(1)
        for moving in (False,True):
            ids=np.flatnonzero(ok & (m==moving))
            runs=np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1)
            for sec in SECONDS:
                samples=int(np.ceil(fs*sec))
                ix=next((r[:samples] for r in runs if len(r)>=samples),None)
                meta=dict(corpus="BROAD",record=name,person="not_reported",mode=mode,
                          phase="slow" if moving else "rest",seconds=sec)
                if ix is None:
                    yield meta,None
                    continue
                rot=Rotation.from_quat(q[ix][:,[1,2,3,0]])
                z=rot.inv().apply([0,0,G])
                lin=a[ix]-z
                if not moving:
                    assert np.median(np.linalg.norm(lin,axis=1)) < .75, name
                v=resample_poly(np.column_stack([lin,g[ix]]),7,100,axis=0,padtype="line")[:sec*20]
                step=round(.1*fs)
                dt=step/fs
                speed=np.linalg.norm(p[ix][step:]-p[ix][:-step],axis=1)/dt
                omega=np.rad2deg((rot[:-step].inv()*rot[step:]).magnitude())/dt
                meta.update(start_s=ix[0]/fs,opt_speed_m_s_median=np.median(speed),
                            opt_rotation_deg_s_median=np.median(omega))
                yield meta,v.reshape(-1,60,6).transpose(0,2,1)


def oxiod(paths):
    for path in paths:
        raw=read_iphone(path)
        t=raw[:,0]-raw[0,0]
        v=np.column_stack([raw[:,10:13]*G,raw[:,4:7]])
        runs=stretches(t,v)
        for sec in SECONDS:
            meta=dict(corpus="OxIOD",record=path.name,mode="walking",phase="slow",seconds=sec,person="user1")
            x=None
            for r in runs:
                tab=t[r]-t[r[0]]
                if tab[-1]+np.median(np.diff(tab))+1e-7 <sec or tab[-1]<sec-.05:
                    continue
                valid=r[tab<sec]
                grid=np.arange(sec*100)/100
                tracks=np.stack([np.interp(grid,t[valid]-t[valid[0]],axis[valid]) for axis in v.T])
                x=resample_poly(tracks,1,5,axis=1,padtype="line").reshape(6,-1,60).transpose(1,0,2)
                meta["start_s"]=t[valid[0]]
                break
            yield meta,x


def classify(windows,refs,models):
    manifest,rows=[],[]
    for meta,x in windows:
        info=dict(meta,eligible=x is not None)
        if x is not None:
            a=x[:,:3]
            info["dc_energy_fraction"]=np.median((a.mean(-1)**2).sum(1)/np.maximum((a**2).mean(-1).sum(1),1e-30))
            for i,(view,rule) in enumerate([(x,"A"),(centered(x),"demean_A")]):
                for enc in ("SI","g"):
                    y=view.copy()
                    y[:,:3]*=1/G if enc=="g" else 1
                    d=next(d for d in decisions(y,refs[i],enc,"convert" if enc=="g" else "keep")
                           if d["method"]=="paired_ratio" and d["policy"]=="forced")
                    rows.append(dict(**meta,encoding=enc,method=rule,convert=d["choice"]=="convert",
                                     agree=d["agree_subgroups"],distance=d["distance"]))
            feat=waveform.features(x)
            for j,tree in enumerate(models):
                for enc in ("SI","g"):
                    p=tree.predict_proba(waveform.encode(feat,j,enc=="g"))[:,1]
                    middle=np.median(p)
                    pred=middle>.5
                    agree=np.sum((np.median(p.reshape(4,-1),axis=1)>.5)==pred)
                    rows.append(dict(**meta,encoding=enc,method=["acc_tree","dual_tree"][j],
                                     convert=pred,agree=agree,distance=-abs(middle-.5)))
        manifest.append(info)
    table=pd.DataFrame(rows)
    table["wrong"]=table.convert!=table.encoding.eq("g")
    return pd.DataFrame(manifest),table


def report(df):
    summary,paired=[],[]
    keys=["record","phase","encoding"]
    for (corpus,seconds), data in df.groupby(["corpus","seconds"]):
        for scope, sub in [("combined",data)]+[(k,g) for k,g in data.groupby("phase") if corpus=="BROAD"]:
            inputs=sub[keys].drop_duplicates().sort_values(keys).copy()
            inputs["ticket"]=np.random.default_rng(917).permutation(len(inputs))
            for budget,fraction in BUDGETS:
                wide=[]
                for method, g in sub.groupby("method"):
                    ranked=g.merge(inputs,on=keys,validate="one_to_one").sort_values(
                        ["agree","distance","ticket"],ascending=[False,True,True])
                    n=round(len(ranked)*fraction)
                    ranked["auto"]=np.arange(len(ranked))<n
                    ranked["auto_wrong"]=ranked.auto & ranked.wrong
                    wide.append(ranked.set_index(keys).auto_wrong.rename(method))
                    summary.append(dict(corpus=corpus,seconds=seconds,scope=scope,budget=budget,method=method,
                        inputs=len(ranked),automatic=n,SI_auto=sum(ranked.auto & ranked.encoding.eq("SI")),
                        si_wrong=sum(ranked.auto_wrong & ranked.encoding.eq("SI")),
                        g_wrong=sum(ranked.auto_wrong & ranked.encoding.eq("g"))))
                w=pd.concat(wide,axis=1)
                paired.append(dict(corpus=corpus,seconds=seconds,scope=scope,budget=budget,
                    old_auto_error_removed=sum(w.A & ~w.demean_A),new_auto_error=sum(~w.A & w.demean_A)))
    pd.DataFrame(summary).to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(paired).to_csv(HERE/"paired.csv",index=False)


def main():
    refs,trees=sources()
    bpaths=sorted((ROOT/"data/BROAD_slow").glob("*_undisturbed_slow_*.hdf5"))
    opaths=sorted((ROOT/"data/OxIOD_raw/slow walking/data1/raw").glob("imu*.csv"))
    assert len(bpaths)==12 and len(opaths)==8
    inv,df=classify([*broad(bpaths),*oxiod(opaths)],refs,trees)
    assert not df.duplicated(["corpus","seconds","record","phase","encoding","method"]).any()
    inv.to_csv(HERE/"intervals.csv",index=False)
    df.to_csv(HERE/"decisions.csv.gz",index=False)
    report(df)


if __name__=="__main__":
    main()
