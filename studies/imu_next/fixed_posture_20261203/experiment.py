import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from external_context_20261202.run import inputs, fit_predict, swap_sets
from fixed_train_audio_20261202.experiment import bootstrap_curve


def run(data):
    meta,features,_,_=inputs(data)
    test,plans=swap_sets(meta)
    aliases=pd.read_csv(HERE.parent/"external_context_20261202/matching_public_raw_files.csv")
    exclude=meta.record_file.isin(pd.concat([aliases["first"],aliases["second"]])).to_numpy()
    keep=~exclude[test]
    test=test[keep]
    plans=[(train[~exclude[train]],seen[keep]) for train,seen in plans]
    assert len(test)==536 and all(len(train)==296 for train,_ in plans)
    assert meta.groupby("record").win.apply(list).map(lambda v:v==[0,1,2]).all()
    record_start=np.arange(len(meta))-meta.win.to_numpy()
    anchor=(3-meta.iloc[test].groupby("record").win.transform("sum")).to_numpy()
    y=meta.label.to_numpy()
    truth=y[test]
    groups,person=np.unique(meta.person.iloc[test],return_inverse=True)
    assert len(groups)==24
    weights=np.random.default_rng(2718).multinomial(24,np.full(24,1/24),2000)
    pred=np.full((2,2,3,20,2,3,len(test)),-1,np.int8)
    matches=[]
    for r in range(3):
        for plan,(train,seen) in enumerate(plans):
            a=features["local"][record_start[train]+(meta.win.to_numpy()[train]+r)%3]
            blocks=[features["local"][record_start[test]+(anchor+r+j)%3] for j in range(3)]
            keys={tuple(row) for row in a}
            for j,v in enumerate(blocks):
                matched=np.array([tuple(row) in keys for row in v])
                for side,mask in enumerate((seen,~seen)):
                    matches.append((r,plan,side,j,mask.sum(),matched[mask].sum()))
            rows=np.r_[train,np.tile(test,3)]
            for mirror in range(2):
                si=meta.person.to_numpy()[rows]%2==mirror
                for u in range(2):
                    acc=features["dag_g"][rows].copy()
                    if u==0:
                        acc[si]=features["dag_si"][rows[si]]
                    x=np.column_stack([acc,np.vstack([a,*blocks])])
                    for k in range(20):
                        p=fit_predict(x,y[rows],np.arange(len(train)),np.arange(len(train),len(rows)),k+1).reshape(3,-1)
                        for side,mask in enumerate((seen,~seen)):
                            pred[u,mirror,r,k,side][:,mask]=p[:,mask]
    assert pred.min()>=0
    np.savez_compressed(HERE/"predictions.npz",predictions=pred,truth=truth,person=person)
    pd.DataFrame(matches,columns=["rotation","plan","side","offset","windows","matches"]).to_csv(HERE/"matches.csv",index=False)
    scores=[]; curves=np.zeros((2,2,3,len(weights)));cell=np.zeros((2,2,3))
    for u,m,r,k,side,j in np.ndindex(pred.shape[:-1]):
        p=pred[u,m,r,k,side,j]
        f=100*f1_score(truth,p,average="macro",labels=np.arange(6))
        cell[u,side,j]+=f/120
        curves[u,side,j]+=100/120*bootstrap_curve(truth,p,person,weights,6)
        scores.append((u,m,r,k+1,side,j,f))
    df=pd.DataFrame(scores,columns=["unit","mirror","rotation","seed","side","offset","macro_f1_pct"])
    df.to_csv(HERE/"scores.csv",index=False)
    tab=df.groupby(["side","offset","unit"]).macro_f1_pct.mean().unstack()
    tab.columns=["mixed","common_g"];tab["gain_pp"]=tab.common_g-tab.mixed
    tab.to_csv(HERE/"cells.csv")
    def effects(z):
        g=z[1]-z[0]
        q=g[:,0]-g[:,1:].mean(axis=1)
        return q[0],q[1],q[0]-q[1]
    results=[(s,v,*np.percentile(w,[2.5,97.5])) for s,v,w in zip(
        ("same","other","interaction"),effects(cell),effects(curves))]
    pd.DataFrame(results,columns=["source","effect_pp","low_pp","high_pp"]).to_csv(HERE/"contrasts.csv",index=False)
    print(tab,results,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))

