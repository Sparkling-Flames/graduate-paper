"""Compare clocks and inertial content on identical user-held and dual-held examples."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
from timing_extract import LABELS

HERE=Path(__file__).resolve().parent
GROUPS=["adg","beh","cfi"]


def main():
    d=pd.read_csv(HERE/"features.csv.gz")
    ct=[c for c in d if c.startswith("creation_")]
    at=[c for c in d if c.startswith("arrival_")]
    imu=[c for c in d if c.startswith("imu_")]
    inputs={"n_only":["n"],"generation":["n",*ct],"delivery":["n",*at],"clocks":["n",*ct,*at],
            "inertial":imu,"combined":[*imu,"n",*ct,*at]}
    models=sorted(d.model.unique())
    assert len(models)==4 and d.user.nunique()==9 and set(d.truth)==set(LABELS)
    pred=[]
    for fold,group in enumerate(GROUPS):
        base=~d.user.isin(list(group))
        for held in ["seen",*models]:
            train=base if held=="seen" else base & d.model.ne(held)
            test=~base if held=="seen" else ~base & d.model.eq(held)
            assert not(set(d.user[train])&set(d.user[test]))
            if held!="seen":
                assert not(set(d.model[train])&set(d.model[test]))
            for name,cols in inputs.items():
                model=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=2,class_weight="balanced",random_state=271,n_jobs=4)
                model.fit(d.loc[train,cols],d.truth[train])
                p=d.loc[test,["user","model","device","start_ns","truth"]].copy()
                p["train_n"],p["fold"],p["task"],p["method"]=train.sum(),fold,"user_only" if held=="seen" else "dual",name
                p["pred"]=model.predict(d.loc[test,cols])
                pred.append(p)
        print("fold",fold,"complete",flush=True)
    p=pd.concat(pred,ignore_index=True)
    p.to_csv(HERE/"predictions.csv.gz",index=False)
    for k,cols in {"overall":[],"model":["model"],"user":["user"]}.items():
        rows=[]
        for key,g in p.groupby(["task","method",*cols]):
            rows.append((*key,len(g),g.truth.nunique(),(g.truth==g.pred).sum(),balanced_accuracy_score(g.truth,g.pred)))
        s=pd.DataFrame(rows,columns=["task","method",*cols,"n","n_classes","correct","macro_recall"])
        s.to_csv(HERE/f"scores_{k}.csv",index=False)
        if k=="overall":
            print(s.to_string(index=False))
    cm=p.groupby(["task","method","truth","pred"]).size().rename("n").reset_index()
    cm.to_csv(HERE/"confusions.csv",index=False)
    assert all(grp.start_ns.count()==len(d) for _,grp in p.groupby(["task","method"]))


if __name__=="__main__":
    main()
