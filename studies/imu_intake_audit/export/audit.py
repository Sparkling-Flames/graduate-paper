"""Audit native mobile streams; public archive names are mapped to stable anonymous ordinals."""
import argparse
from itertools import chain
import json
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
from scipy.signal import resample_poly

import importlib.util
spec = importlib.util.spec_from_file_location("slow_experiment", ROOT/"studies/imu_validation_dec/slow/run.py")
slow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slow)
from evaluate import G, stretches, decisions, opening
import waveform


def segment(v, sec):
    t,axes=v[:,0],v[:,1:]
    if sec==96:
        return opening(dict(t=t,acc=axes[:,:3],gyro=axes[:,3:]))[0]
    for ix in stretches(t,axes):
        elapsed=t[ix]-t[ix[0]]
        if elapsed[-1]+np.median(np.diff(elapsed))+1e-7<sec or elapsed[-1]<sec-.05:
            continue
        use=ix[elapsed<sec]
        grid=np.arange(sec*100)/100
        tracks=np.stack([np.interp(grid,t[use]-t[use[0]],axis[use]) for axis in axes.T])
        return resample_poly(tracks,1,5,axis=1,padtype="line").reshape(6,-1,60).transpose(1,0,2)
    return None


def triple(df, prefix):
    return df[[prefix+x for x in "XYZ"]].to_numpy(float)


def physical(t, raw, grav, acc):
    """Check acceleration decomposition at shared valid instants; allow a small relative sensor lag."""
    v = np.column_stack([raw,grav,acc])
    v[np.linalg.norm(grav,axis=1)<.01] = np.nan
    runs = stretches(t,v)
    gmag = np.median(np.linalg.norm(grav[np.isfinite(v).all(1)],axis=1))
    native = next((name for name,unit in (("g",1),("SI",G)) if abs(gmag/unit-1)<=.1),"unknown")
    # Use the same interior samples for every lag, restricted to each continuous clock stretch.
    lengths = [r for r in runs if t[r[-1]]-t[r[0]]>.4]
    offsets = np.linspace(-.15,.15,31)
    losses = np.zeros((3,len(offsets)))
    n = 0
    for r in lengths:
        mid = r[(t[r]>=t[r[0]]+.15)&(t[r]<=t[r[-1]]-.15)]
        n += len(mid)
        for j,dt in enumerate(offsets):
            shifted=np.column_stack([np.interp(t[mid]+dt,t[r],axis[r]) for axis in raw.T])
            residual = shifted-grav[mid]
            for k,scale in enumerate((1,1/G,G)):
                losses[k,j] += np.sum((residual-scale*acc[mid])**2)
    if not n:
        return dict(gravity=gmag,gravity_unit=native,evidence="unresolved")
    score=np.sqrt(losses.min(1)/(3*n))
    order=np.argsort(score)
    winner=int(order[0])
    ratio=score[order[1]]/max(score[winner],1e-15)
    winner_unit= {("SI",0):"SI",("SI",2):"g",("g",0):"g",("g",1):"SI"}.get((native,winner),"unknown")
    return dict(gravity=gmag,gravity_unit=native,best_factor=(1,1/G,G)[winner],rmse_same=score[0],
                rmse_divide=score[1],rmse_multiply=score[2],separation=ratio,
                evidence=winner_unit if ratio>=2 and winner_unit!="unknown" else "unresolved")


def angular_reference(t,grav,gyro):
    mag=np.linalg.norm(grav,axis=1)
    axes=np.column_stack([grav,gyro])
    axes[mag<.01]=np.nan
    loss=np.zeros((3,2))
    null_loss=0.
    n=0
    for ix in stretches(t,axes):
        if t[ix[-1]]-t[ix[0]]<.3:
            continue
        grid=np.arange(t[ix[0]],t[ix[-1]]-.1,.05)
        interp=lambda when,v: np.column_stack([np.interp(when,t[ix],axis[ix]) for axis in v.T])
        lo,hi=(interp(grid+dt,grav) for dt in (0,.1))
        lo/=np.linalg.norm(lo,axis=1,keepdims=True)
        hi/=np.linalg.norm(hi,axis=1,keepdims=True)
        change=(hi-lo)/.1
        null_loss+=np.sum(change**2)
        predicted=np.cross(interp(grid+.05,gyro),(lo+hi)/2)
        for j,scale in enumerate((1,np.pi/180,180/np.pi)):
            for k,sign in enumerate((-1,1)):
                loss[j,k]+=np.sum((change-sign*scale*predicted)**2)
        n+=len(grid)
    if not n:
        return "unresolved",np.nan,np.nan
    errors=np.sqrt(loss.min(1)/n)
    order=np.argsort(errors)
    ratio=errors[order[1]]/max(errors[order[0]],1e-15)
    unit=("rad/s","deg/s","unknown")[order[0]]
    vs_null=np.sqrt(null_loss/n)/max(errors[order[0]],1e-15)
    return (unit if min(ratio,vs_null)>=2 else "unresolved"),ratio,vs_null


def phone(path):
    with ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if PurePosixPath(n).name.startswith("trial_") and n.endswith(".csv"))
        assert len(names)==646
        for i,name in enumerate(names,1):
            df=pd.read_csv(z.open(name))
            t=df.elapsedMillis.to_numpy(float)/1000
            a,g=triple(df,"motionUserAcceleration"),triple(df,"motionRotationRate")
            raw,grav=triple(df,"accelerometerAcceleration"),triple(df,"motionGravity")
            info=physical(t,raw,grav,a)
            info["gyro_evidence"],info["gyro_separation"],info["gyro_vs_no_rotation"]=angular_reference(t,grav,g)
            yield dict(corpus="ThreePositions",file=i,activity=PurePosixPath(name).parent.name,**info), np.column_stack([t,a,g])


def airpod(path):
    obs=[json.loads(i) for i in path.read_text().splitlines()]
    assert obs[0]["source"]=="device"
    obs=[o for o in obs if o["type"]=="sample"]
    g=np.median([np.linalg.norm(o["grav"]) for o in obs])
    return dict(corpus="AirPods",file=1,activity="head_shake",gyro_evidence="rad/s",gravity=g,evidence="g"), np.array([[o["t"],*o["acc"],*o["rot"]] for o in obs])


def watches(path, manifest_path):
    manifest=pd.read_csv(manifest_path)
    assert len(manifest)==492
    with ZipFile(path) as z:
        names=set(z.namelist())
        assert not any("data_dictionary" in n.lower() for n in names)
        missing=0
        for i,row in manifest.iterrows():
            for side,placement in enumerate(("wrist","waist")):
                source=row[placement+"_file"]
                if pd.isna(source):
                    continue
                filename="Dataset/"+source.split("/Dataset/")[-1]
                if filename not in names:
                    missing+=1
                    continue
                cols=["timestamp"]+[s+a for s in ("userAcceleration","rotationRate","gravity") for a in "XYZ"]
                df=pd.read_csv(z.open(filename),usecols=cols)
                t=df.timestamp.to_numpy()/1000
                t-=t[0]
                a,g,grav=(triple(df,k) for k in ("userAcceleration","rotationRate","gravity"))
                gm=np.median(np.linalg.norm(grav,axis=1))
                yield dict(corpus="MoveSmart",file=2*i+1+side,activity=row.activity,placement=placement,gyro_evidence="rad/s",
                           gravity=gm,evidence="g"), np.column_stack([t,a,g])
        assert missing==1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone",type=Path,required=True)
    parser.add_argument("--airpods",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True,help="Directory with DAGHAR_standardized_v2.zip")
    parser.add_argument("--watches",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    args=parser.parse_args()
    slow.ROOT=args.data.parent
    if args.data.name!="data":
        parser.error("Expected a directory named data")
    refs,models=slow.sources()
    items,results=[],[]
    for meta,v in chain(phone(args.phone),[airpod(args.airpods)],watches(args.watches,args.manifest)):
        t=v[:,0]
        runs=stretches(t,v[:,1:])
        longest=max([t[ix[-1]]-t[ix[0]] for ix in runs],default=0.)
        item=dict(**meta,rows=len(v),max_continuous_seconds=longest)
        for sec in (96,24,12):
            x=segment(v,sec)
            item[f"eligible_{sec}"]=x is not None
            if x is None:
                continue
            for m,view,ref in (("ratio",x,refs[0]),("demean_ratio",slow.centered(x),refs[1])):
                d=next(r for r in decisions(view,ref,"native","keep") if r["method"]=="paired_ratio" and r["policy"]=="forced")
                results.append(dict(corpus=meta["corpus"],file=meta["file"],seconds=sec,method=m,
                                    unit="g" if d["choice"]=="convert" else "SI",agree=d["agree_subgroups"],distance=d["distance"]))
            feat=waveform.features(x)
            for dual,model in enumerate(models):
                pred=model.predict_proba(waveform.encode(feat,dual,False))[:,1]
                p=np.median(pred)
                results.append(dict(corpus=meta["corpus"],file=meta["file"],seconds=sec,method=("acc_tree","dual_tree")[dual],
                                    unit="g" if p>.5 else "SI",agree=sum((np.median(pred.reshape(4,-1),axis=1)>.5)==(p>.5)),distance=-abs(p-.5)))
        items.append(item)
    inventory=pd.DataFrame(items)
    inventory.to_csv(HERE/"native_inventory.csv",index=False)
    predictions=pd.DataFrame(results)
    predictions.to_csv(HERE/"native_predictions.csv",index=False)
    truth=inventory[["corpus","file","evidence"]]
    df=predictions.merge(truth,validate="many_to_one")
    df["adjudicated"]=df.evidence.isin(["g","SI"])
    df["wrong"]=df.unit!=df.evidence
    totals=[]
    for (dataset,sec,method),group in df.groupby(["corpus","seconds","method"]):
        group=group.sort_values(["agree","distance","file"],ascending=[False,True,True])
        for fraction in (1,13/17):
            accepted=group.iloc[:round(len(group)*fraction)]
            totals.append(dict(corpus=dataset,seconds=sec,method=method,fraction=fraction,target_files=len(group),adjudicated_total=sum(group.adjudicated),automatic=len(accepted),known_auto=sum(accepted.adjudicated),unknown_auto=sum(~accepted.adjudicated),
                               SI_magnified=sum(accepted.wrong & accepted.evidence.eq("SI")),g_missed=sum(accepted.wrong & accepted.evidence.eq("g"))))
    pd.DataFrame(totals).to_csv(HERE/"native_scores.csv",index=False)
    print(inventory.groupby(["corpus","evidence"]).size())
    print(inventory.groupby("corpus")[["eligible_96","eligible_24","eligible_12"]].sum())
    print(pd.DataFrame(totals).to_string(index=False))


if __name__=="__main__":
    main()
