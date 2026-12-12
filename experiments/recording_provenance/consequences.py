"""Downstream joins and temporal exclusion on the later public release."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from hhar import HERE, DATA
from lineage import GYRO, split_file


def support(row):
    parts=[list(map(int,item.split("-"))) for item in row.source_intervals_inclusive.split("|")]
    return np.concatenate([np.arange(a,b+1) for a,b in parts])


def intensity(x):
    rms=np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1)))
    return np.log10(max(rms,1e-5))


def temporal_exclusion(d):
    rows=[]
    for (dataset,record),g in d[d.split=="test"].groupby(["dataset","record"]):
        true=np.unique(np.concatenate([support(r) for r in g.itertuples()]))
        claimed=np.unique(np.concatenate([np.arange(i,i+150) for i in g.released_index]))
        rows.append((dataset,record,g.user.iloc[0],len(g),len(true),len(claimed),len(np.intersect1d(true,claimed))))
    return pd.DataFrame(rows,columns=["dataset","record","user","test_windows","true_samples","claimed_samples","removed_true_samples"])


def auxiliary_task(d):
    person_rows=[]
    window_results=[]
    rng=np.random.default_rng(271)
    with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as release:
        for dataset,rawfile in [("MotionSense","MotionSense_A_DeviceMotion.zip"),("UCI","HAPT_source.zip")]:
            parts=[]
            for split in ["train","test"]:
                with split_file(release,dataset,split) as f:
                    v=pd.read_csv(f,usecols=lambda c:c in GYRO or c in ["user","serial","activity code","window"])
                v["split"]=split
                parts.append(v)
            x=pd.concat(parts).rename(columns={"activity code":"activity"})
            x=x.merge(d[d.dataset==dataset],on=["split","user","activity","window","serial"],validate="one_to_one")
            assert all(x.max_abs_error<1e-5)
            x["aligned"]=np.nan
            x["released"]=np.nan
            with ZipFile(DATA/rawfile) as raw:
                for record,sub in x.groupby("record"):
                    if dataset=="MotionSense":
                        with raw.open("A_DeviceMotion_data/"+record) as f:
                            acc=pd.read_csv(f,usecols=[f"userAcceleration.{a}" for a in "xyz"]).to_numpy()
                    else:
                        with raw.open("RawData/"+record.replace("gyro","acc")) as f:
                            acc=np.loadtxt(f)
                    for row in sub.itertuples():
                        x.loc[row.Index,"aligned"]=intensity(acc[support(row)])
                        x.loc[row.Index,"released"]=intensity(acc[row.released_index:row.released_index+150])
            train=x.split.eq("train").to_numpy()
            test=x.split.eq("test").to_numpy()
            x["shuffled"]=x.aligned
            for _,sub in x[train].groupby(["user","activity"]):
                x.loc[sub.index,"shuffled"]=rng.permutation(sub.aligned)
            gyro=x[GYRO].to_numpy().reshape(-1,3,60)
            mag=np.linalg.norm(gyro,axis=1,keepdims=True)
            v=np.concatenate([gyro,mag],axis=1)
            features=np.concatenate([v.mean(2),v.std(2),np.abs(v).mean(2),np.ptp(v,axis=2),
                                    np.abs(np.diff(v,axis=2)).mean(2)],axis=1)
            assert set(x[train].user).isdisjoint(x[test].user)
            for condition in ["aligned","released","shuffled"]:
                model=RandomForestRegressor(n_estimators=150,min_samples_leaf=4,random_state=271,n_jobs=4)
                model.fit(features[train],x.loc[train,condition])
                te=x[test].copy()
                te["prediction"]=model.predict(features[test])
                te["absolute_error"]=(te.aligned-te.prediction).abs()
                for uid,sub in te.groupby("user"):
                    person_rows.append((dataset,condition,uid,len(sub),sub.absolute_error.mean()))
                te["condition"]=condition
                window_results.append(te[["dataset","user","record","window","activity","aligned","released","condition","prediction"]])
    pd.concat(window_results).to_csv(HERE/"auxiliary_predictions.csv.gz",index=False)
    return pd.DataFrame(person_rows,columns=["dataset","training_targets","user","n","mean_absolute_error_log10_g"])


if __name__=="__main__":
    lineage=pd.read_csv(HERE/"source_windows_v2.csv.gz")
    lineage["serial"]=[int(r.split("_")[1][3:]) if ds=="UCI" else int(r.split("/")[0].split("_")[-1])
                       for ds,r in zip(lineage.dataset,lineage.record)]
    masks=temporal_exclusion(lineage)
    masks.to_csv(HERE/"exclusion.csv",index=False)
    print(masks.groupby("dataset")[["true_samples","claimed_samples","removed_true_samples"]].sum())
    scores=auxiliary_task(lineage)
    scores.to_csv(HERE/"auxiliary_folds.csv",index=False)
    print(scores.groupby(["dataset","training_targets"]).mean_absolute_error_log10_g.mean())
    for name,g in scores.groupby("dataset"):
        by_user=g.pivot(index="user",columns="training_targets",values="mean_absolute_error_log10_g")
        diff=(by_user.released-by_user.aligned).to_numpy()
        boot=np.random.default_rng(271).choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
        print(name,"paired MAE reduction and person-bootstrap interval:",diff.mean(),np.quantile(boot,[.025,.975]))
