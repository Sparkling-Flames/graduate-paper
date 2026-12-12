"""Raw-frame intersection in both leave-one-dataset-out transfer directions."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def get_views():
    source=pd.read_csv(ROOT/"experiments/recording_provenance/source_windows_v2.csv.gz").query("dataset=='UCI'")
    out=[]
    for r in source.itertuples():
        segments=[tuple(map(int,s.split("-"))) for s in r.source_intervals_inclusive.split("|")]
        frame=np.concatenate([np.arange(a,b+1) for a,b in segments])
        out.append(("DAGHAR-UCI",r.split,r.user,r.record,r.window,r.activity,frame))
    with ZipFile(ROOT/"data/HAPT_source.zip") as z:
        bounds=np.loadtxt(z.open("RawData/labels.txt"),dtype=int)
    for rec,u in np.unique(bounds[:,:2],axis=0):
        labs=bounds[bounds[:,0]==rec]
        frames=np.concatenate([np.arange(a-1,b) for _,_,_,a,b in labs])
        remap=np.array([0,2,3,4,0,1,5,6,6,6,6,6,6])
        truth=np.concatenate([np.repeat(remap[act],b-a+1) for _,_,act,a,b in labs])
        n20=(2*len(frames)+4)//5
        low=truth[np.round(np.linspace(0,len(truth)-1,n20)).astype(int)]
        for w in range(n20//60):
            y=np.bincount(low[w*60:(w+1)*60]).argmax()
            out.append(("SwAV-HAPT","train" if u<=21 else ("validation" if u<=27 else "test"),
                u,f"gyro_exp{rec:02}_user{u:02}.txt",w,y,frames[150*w:150*(w+1)]))
    return pd.DataFrame(out,columns=["view","split","user","record","window","label","frames"])


def main():
    d=get_views()
    rows=[]
    unique=[]
    for target,source in [("SwAV-HAPT","DAGHAR-UCI"),("DAGHAR-UCI","SwAV-HAPT")]:
        tr=d[(d.view==source)&(d.split=="train")]
        source_frames={rec:np.unique(np.concatenate(g.frames.to_list())) for rec,g in tr.groupby("record")}
        for (split,rec),g in d[(d.view==target)&(d.split!="train")].groupby(["split","record"]):
            available=source_frames.get(rec,np.array([],int))
            union=np.unique(np.concatenate(g.frames.to_list()))
            unique.append((target,source,split,rec,len(union),np.intersect1d(union,available).size))
            for r in g.itertuples():
                n=len(r.frames)
                seen=np.isin(r.frames,available).sum()
                rows.append((target,source,split,r.user,rec,r.window,r.label,n,seen,len(available)>0,r.user in set(tr.user)))
    result=pd.DataFrame(rows,columns=["target","source","split","user","record","window","label","n_samples","n_seen","seen_record","seen_person"])
    result["fraction_seen"]=result.n_seen/result.n_samples
    result.to_csv(HERE/"raw_overlap.csv.gz",index=False)
    pd.DataFrame(unique,columns=["target","source","split","record","unique_samples","seen_unique_samples"]).to_csv(HERE/"exposure_records.csv",index=False)
    test=result[result.split=="test"]
    print(test.groupby("target").agg(n=("window","size"),people=("user","nunique"),shared=("seen_person","mean"),
              any_overlap=("n_seen",lambda s:(s>0).sum()),full=("fraction_seen",lambda s:(s==1).sum()),samples=("n_samples","sum"),seen=("n_seen","sum")).to_string())
    h=test[test.target=="SwAV-HAPT"].copy()
    h["rec"]=h.record.str.extract(r"exp(\d+)").astype(int)
    print(h.groupby(h.label==6).fraction_seen.agg(["size","mean",lambda s:(s>0).sum()]))
    y=h.label==6
    print("exposure-only diagnostic",roc_auc_score(y,-h.fraction_seen),average_precision_score(y,-h.fraction_seen))
    preds=pd.read_csv(HERE/"swav_windows.csv.gz")
    p=preds.merge(h[["user","rec","window","fraction_seen","label"]],on=["user","rec","window","label"],validate="many_to_one")
    assert len(p)==len(preds)
    metrics=[]
    for (ck,sc),g in p.groupby(["checkpoint","acc_scale"]):
        for pop,m in [("all",np.ones(len(g),bool)),("none",g.fraction_seen==0),("some",g.fraction_seen>0)]:
            sub=g[m]
            for score in ["distance","diversity"]:
                y=sub.label==6
                metrics.append((ck,sc,pop,len(sub),int(y.sum()),score,roc_auc_score(y,sub[score]) if y.nunique()==2 else np.nan,
                                average_precision_score(y,sub[score]) if y.nunique()==2 else np.nan))
    pd.DataFrame(metrics,columns=["checkpoint","scale","stratum","n","n_positive","score","auc","ap"]).to_csv(HERE/"exposure_metrics.csv",index=False)


if __name__=="__main__":
    main()
