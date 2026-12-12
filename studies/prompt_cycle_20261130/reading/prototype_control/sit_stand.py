"""Post-hoc class harmonization: remove HAPT lying-related transitions."""
import numpy as np
import pandas as pd
from run import HERE, records, metrics

if __name__=="__main__":
    test=pd.read_csv(HERE/"test_windows.csv.gz").query('dataset=="HAPT" and fully_known').copy()
    test["record"]=test.record.astype(str)
    labels={}
    for ds,person,rec,hz,y,_ in records(with_signal=False):
        if ds!="HAPT":
            break
        for i in range(len(y)//(3*hz)):
            labels[person,rec,i]=y[i*3*hz:(i+1)*3*hz]
    rows=[]
    for r in test.itertuples():
        y=labels[r.person,r.record,r.window]
        if np.isin(y,[9,10,11,12]).any():
            continue
        rows.append((r.person,r.distance_locked,r.diversity_true,
                     np.bincount(y).argmax() in (7,8),y[len(y)//2] in (7,8),np.isin(y,[7,8]).any()))
    d=pd.DataFrame(rows,columns=["person","distance_locked","diversity_true","majority","center","any_transition"])
    scores=[]
    for truth in ["majority","center","any_transition"]:
        for method in ["distance_locked","diversity_true"]:
            auc,ap=metrics(d[truth],d[method])
            scores.append((truth,method,len(d),d[truth].sum(),auc,ap))
    out=pd.DataFrame(scores,columns=["truth","method","n","positives","AUROC","AP"])
    out.to_csv(HERE/"hapt_sit_stand.csv",index=False)
    print(out.round(4).to_string(index=False))
