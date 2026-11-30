"""Test the HHAR timestamp finding against WISDM raw phone recordings, three shared classes."""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from timing_extract import clock_features,signal_features,DTYPE,SEC,HERE

ACT={"A":"walk","D":"sit","E":"stand"}
DATA=HERE.parents[2]/"data/WISDM_507.zip"


def wisdm():
    output=[]
    with ZipFile(DATA) as z:
        for path in sorted(p for p in z.namelist() if p.startswith("wisdm-dataset/raw/phone/accel/data_") and p.endswith(".txt")):
            d=pd.read_csv(z.open(path),header=None,names=["user","act","t","x","y","z"])
            d.z=d.z.str.rstrip(";").astype(float)
            a=np.empty(len(d),dtype=DTYPE)
            a["t"],a["v"]=d.t,d[["x","y","z"]]
            a["y"]=pd.Categorical(d.act,categories=list(ACT)).codes
            u=int(d.user.iloc[0])
            dt=np.diff(a["t"])
            cuts=np.r_[0,np.flatnonzero((dt<=0)|(dt>150_000_000))+1,len(a)]
            groups=defaultdict(list)
            for l,r in zip(cuts[:-1],cuts[1:]):
                ids=(a["t"][l:r]-a["t"][l])//(3*SEC)
                br=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]+l
                for left,right in zip(br[:-1],br[1:]):
                    y=a["y"][left]
                    if y<0 or right-left<4 or a["t"][right-1]-a["t"][left]<2_800_000_000 or not np.all(a["y"][left:right]==y):
                        continue
                    start=a["t"][l]+(a["t"][left]-a["t"][l])//(3*SEC)*(3*SEC)
                    groups[y].append((left,right,start))
            for y,records in groups.items():
                for idx in np.rint(np.linspace(0,len(records)-1,min(12,len(records)))).astype(int):
                    left,right,start=records[idx]
                    w=a[left:right]
                    row={"dataset":"WISDM","user":str(u),"device":"phone","truth":list(ACT.values())[y],"start_ns":start,"n":len(w),"fold":u%3}
                    for prefix,vals in [("creation",clock_features(w["t"])),("imu",signal_features(w,start))]:
                        row.update({f"{prefix}_{j}":v for j,v in enumerate(vals)})
                    output.append(row)
    return pd.DataFrame(output)


def run():
    h=pd.read_csv(HERE/"features.csv.gz")
    h=h[h.truth.isin(ACT.values())].copy()
    h["dataset"]="HHAR"
    h["fold"]=h.user.map({u:i for i,grp in enumerate(["adg","beh","cfi"]) for u in grp})
    w=wisdm()
    w.to_csv(HERE/"wisdm_features.csv.gz",index=False)
    d=pd.concat([h,w],ignore_index=True)
    cols=["n"]+[c for c in h if c.startswith("creation_")]
    sig=[c for c in h if c.startswith("imu_")]
    res=[]
    for target in ["HHAR","WISDM"]:
        in_target=d.dataset.eq(target)
        plan=[("other_dataset",-1,~in_target,in_target)]
        for f in range(3):
            plan.append(("same_dataset",f,in_target & d.fold.ne(f),in_target & d.fold.eq(f)))
        for split,f,train,test in plan:
            for method,features in {"count":["n"],"generation":cols,"inertial":sig,"fusion":sig+cols}.items():
                model=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=2,class_weight="balanced",random_state=271,n_jobs=4)
                model.fit(d.loc[train,features],d.truth[train])
                p=d.loc[test,["dataset","user","device","truth","start_ns"]].copy()
                p["prediction"]=model.predict(d.loc[test,features])
                p["scenario"],p["fold"],p["method"]=split,f,method
                res.append(p)
    all_p=pd.concat(res,ignore_index=True)
    all_p.to_csv(HERE/"transfer_predictions.csv.gz",index=False)
    for suffix,extra in [("scores",[]),("by_user",["user"])]:
        rows=[]
        cols=["dataset","scenario","method"]+extra
        for key,p in all_p.groupby(cols):
            rows.append((*key,len(p),p.user.nunique(),balanced_accuracy_score(p.truth,p.prediction)))
        s=pd.DataFrame(rows,columns=cols+["windows","persons","macro_recall"])
        s.to_csv(HERE/f"transfer_{suffix}.csv",index=False)
        if not extra:
            print(s.to_string(index=False))


if __name__=="__main__":
    run()
