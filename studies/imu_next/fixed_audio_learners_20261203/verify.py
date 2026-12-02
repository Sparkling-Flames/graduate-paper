"""Independently reconstruct paired learner and posture results from saved predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
POSTURE=HERE.parent/"fixed_posture_20261203"
OUTER=HERE.parent/"outer_record_choice_20261203"


def summarize(path, model, reference):
    with np.load(path) as data:
        target=data["truth"].astype(int)
        person=data["person"].astype(int)
        pred=data["predictions"].reshape(2,-1,2,3,len(target))
    n=len(np.unique(person)); classes=len(np.unique(target))
    w=np.random.default_rng(2718).multinomial(n,np.full(n,1/n),2000)
    w=np.vstack([np.ones(n,int),w])
    curves=np.zeros((2,2,3,len(w)))
    for u,k,side,j in np.ndindex(pred.shape[:-1]):
        p=pred[u,k,side,j]
        counts=np.bincount((person*classes+target)*classes+p,minlength=n*classes**2).reshape(n,classes,classes)
        num=2*(w@counts.diagonal(axis1=1,axis2=2))
        den=w@(counts.sum(axis=1)+counts.sum(axis=2))
        statistic=100*np.divide(num,den,out=np.zeros_like(num,float),where=den>0).mean(1)
        curves[u,side,j]+=statistic/pred.shape[1]
    gains=curves[1]-curves[0]
    unused=gains[:,1:].mean(1)
    effects=gains[:,0]-unused
    for key,curve in zip(("same","other","interaction"),[*effects,effects[0]-effects[1]]):
        expected=reference.loc[key,["effect_pp","low_pp","high_pp"]].to_numpy()
        np.testing.assert_allclose([curve[0],*np.percentile(curve[1:],[2.5,97.5])],expected,atol=1e-8)
    return [(model,src,block,x[0],*np.percentile(x[1:],[2.5,97.5]))
            for i,src in enumerate(("same","other")) for block,x in (("referenced",gains[i,0]),("unused",unused[i]))]


def verify():
    rows=[]
    ref=pd.read_csv(HERE/"contrasts.csv").set_index(["model","source"])
    for model in ref.index.get_level_values(0).unique():
        rows.extend(summarize(HERE/(model+".npz"),model,ref.loc[model]))
    rows.extend(summarize(POSTURE/"predictions.npz","motionsense",pd.read_csv(POSTURE/"contrasts.csv").set_index("source")))
    pd.DataFrame(rows,columns=["model","source","block","gain_pp","low_pp","high_pp"]).to_csv(
        HERE/"rank_intervals.csv",index=False)
    with np.load(OUTER/"outer_predictions.npz") as d:
        p=d["predictions"]; truth=d["truth"].astype(int)
    scores=[]
    for group in p:
        cm=np.array([np.bincount(15*truth+pred,minlength=225).reshape(15,15) for pred in group])
        scores.append((200*cm.diagonal(axis1=1,axis2=2)/(cm.sum(1)+cm.sum(2))).mean())
    np.testing.assert_allclose(scores,pd.read_csv(OUTER/"pooled.csv").outer_macro_f1_pct,atol=1e-8)
    print("Verified contrasts, bootstrap intervals and all five outer policies.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        verify()

