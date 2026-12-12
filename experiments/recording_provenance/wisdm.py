"""Independent, subject-disjoint replication of the timestamp-only control."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from hhar import HERE, DATA


def extract():
    rows=[]
    with ZipFile(DATA/"WISDM_507.zip") as z:
        for name in sorted(z.namelist()):
            if not name.startswith("wisdm-dataset/raw/") or "/accel/" not in name or not name.endswith(".txt"):
                continue
            device=name.split("/")[2]
            with z.open(name) as f:
                d=pd.read_csv(f,names=["user","act","t","x","y","z"])
            d.z=pd.to_numeric(d.z.astype(str).str.rstrip(";"),errors="coerce")
            for (uid,act,interval),g in d.groupby(["user","act", d.t//5_000_000_000],sort=False):
                if len(g)<40 or g.isna().any().any():
                    continue
                t=np.sort(g.t.to_numpy())
                dt=np.diff(t)/1e6
                if t[-1]-t[0]<4.8e9 or dt.max()>250:
                    continue
                x=g[["x","y","z"]].to_numpy()
                v=np.column_stack([x,np.linalg.norm(x,axis=1)])
                timing=[len(g),dt.mean(),dt.std(),*np.quantile(dt,[0,.1,.25,.5,.75,.9,1])]
                rows.append((uid,device,act,interval,*timing,*v.mean(0),*v.std(0),*np.ptp(v,axis=0)))
    return pd.DataFrame(rows,columns=["user","device","activity","bin",*[f"t{i}" for i in range(10)],*[f"m{i}" for i in range(12)]])


def scores(d):
    rows=[]
    rng=np.random.default_rng(271)
    folds=np.array_split(rng.permutation(sorted(d.user.unique())),5)
    for device,g in d.groupby("device"):
        for task,group in [("all",g),("walk_sit_stand",g[g.activity.isin(list("ADE"))])]:
            group=group.copy()
            labels=sorted(group.activity.unique())
            for user,sub in group.groupby("user"):
                mapping=dict(zip(labels,rng.permutation(labels)))
                group.loc[sub.index,"shuffled"]=sub.activity.map(mapping)
            for fold,people in enumerate(folds):
                train=group[~group.user.isin(people)]
                test=group[group.user.isin(people)]
                for view,prefix,target in [("time","t","activity"),("motion","m","activity"),("shuffled_time","t","shuffled")]:
                    cols=[c for c in group if c.startswith(prefix) and c[1:].isdigit()]
                    model=RandomForestClassifier(n_estimators=60,min_samples_leaf=4,class_weight="balanced_subsample",n_jobs=4,random_state=271)
                    model.fit(train[cols],train[target])
                    pred=pd.Series(model.predict(test[cols]),index=test.index)
                    for user,sub in test.groupby("user"):
                        if len(set(sub.activity))!=len(labels):
                            continue
                        rows.append((device,task,user,fold,view,len(sub),balanced_accuracy_score(sub[target],pred[sub.index])))
    return pd.DataFrame(rows,columns=["device","task","user","fold","view","windows","balanced_accuracy"])


if __name__=="__main__":
    windows=extract()
    result=scores(windows)
    result.to_csv(HERE/"wisdm_folds.csv",index=False)
    print(result.groupby(["device","task","view"]).balanced_accuracy.agg(["count","mean"]))
