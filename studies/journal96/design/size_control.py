"""Post-hoc matched-size check for seen-model versus held-model training."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from timing_eval import GROUPS

HERE=Path(__file__).resolve().parent
d=pd.read_csv(HERE/"features.csv.gz")
previous=pd.read_csv(HERE/"predictions.csv.gz")
p=[]
cols=["n"]+[c for c in d if c.startswith(("creation_","arrival_"))]
for fold,users in enumerate(GROUPS):
    source=d[~d.user.isin(list(users))]
    for j,model in enumerate(sorted(d.model.unique())):
        pool=source[source.model!=model]
        # Match exact class and person counts of the strict fold, but allow seen hardware.
        rng=np.random.default_rng([271,fold,j])
        select=[]
        for (u,y),group in source.groupby(["user","truth"]):
            quota=((pool.user==u)&(pool.truth==y)).sum()
            select.extend(rng.choice(group.index,quota,replace=False))
        assert len(select)==len(pool)
        test=d[d.user.isin(list(users))&d.model.eq(model)]
        fit=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=2,class_weight="balanced",random_state=271,n_jobs=4)
        fit.fit(d.loc[select,cols],d.loc[select,"truth"])
        pred=test[["user","model","device","start_ns","truth"]].copy()
        pred["size_matched_seen"]=fit.predict(test[cols])
        p.append(pred)
x=pd.concat(p)
truth=previous[(previous.task=="dual")&(previous.method=="clocks")][["user","model","device","start_ns","truth","pred"]]
x=x.merge(truth,on=["user","model","device","start_ns","truth"],validate="one_to_one")
res=[]
for key,g in [("ALL",x),*list(x.groupby("model"))]:
    res.append((key,len(g),balanced_accuracy_score(g.truth,g.size_matched_seen),balanced_accuracy_score(g.truth,g.pred)))
result=pd.DataFrame(res,columns=["model","n","matched_size_seen_model","held_model"])
result.to_csv(HERE/"training_size_control.csv",index=False)
print(result)
