"""Scope control: five-way activity recognition using only the published UCI gyro."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from lineage import GYRO, split_file
from hhar import DATA, HERE

if __name__=="__main__":
    lineage=pd.read_csv(HERE/"source_windows_v2.csv.gz").query('dataset=="UCI"').copy()
    lineage["serial"]=lineage.record.str.extract(r"exp(\d+)").astype(int)
    with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as z:
        splits=[]
        for split in ["train","test"]:
            with split_file(z,"UCI",split) as f:
                d=pd.read_csv(f,usecols=lambda c:c in GYRO or c in ["user","serial","activity code","window"])
            d["split"]=split
            splits.append(d)
    d=pd.concat(splits).rename(columns={"activity code":"activity"})
    d=d.merge(lineage,on=["user","serial","activity","window","split"],validate="one_to_one")
    gyro=d[GYRO].to_numpy().reshape(-1,3,60)
    v=np.concatenate([gyro,np.linalg.norm(gyro,axis=1,keepdims=True)],axis=1)
    x=np.concatenate([v.mean(2),v.std(2),np.ptp(v,axis=2),np.abs(np.diff(v,axis=2)).mean(2)],axis=1)
    rows=[]
    for tr,mask in [("all",d.split.eq("train")),("continuous",d.split.eq("train") & d.pieces.eq(1))]:
        model=RandomForestClassifier(n_estimators=150,min_samples_leaf=3,n_jobs=4,random_state=271,class_weight="balanced_subsample")
        model.fit(x[mask],d.activity[mask])
        for user,g in d[d.split=="test"].groupby("user"):
            for population,vv in [("all",g),("continuous",g[g.pieces==1]),("stitched",g[g.pieces>1])]:
                if len(vv):
                    pred=model.predict(x[vv.index])
                    rows.append((tr,population,user,len(vv),vv.activity.nunique(),balanced_accuracy_score(vv.activity,pred),
                                 np.mean(vv.activity.to_numpy()==pred)))
    out=pd.DataFrame(rows,columns=["training","evaluation","user","count","classes","balanced_accuracy","accuracy"])
    out.to_csv(HERE/"action_control.csv",index=False)
    print(out.groupby(["training","evaluation"]).accuracy.mean())
