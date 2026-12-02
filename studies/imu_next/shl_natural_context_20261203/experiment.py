"""Paired exposure to naturally shared Wi-Fi updates and disjoint outer update selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from sources import challenge, preview

HERE=Path(__file__).resolve().parent
SEEDS=range(1,21)
NAMES=("published","converted","rms")


def score(y,p,labels):
    c=np.bincount(y*9+p,minlength=81).reshape(9,9)
    denom=(c.sum(0)+c.sum(1))[labels]
    return 100*np.mean(np.divide(2*c.diagonal()[labels],denom,out=np.zeros(len(labels)),where=denom>0))


def prepare(meta,n):
    rng=np.random.default_rng(1203)
    meta=meta.sort_values(["session","second"])
    multi=[];single=[]
    for (session,donor),g in meta.groupby(["session","donor"],sort=True):
        assert g.label.nunique()==1
        if len(g)==1:
            single.append(g.index[0]);continue
        a,t=g.index[[0,-1]]
        if rng.integers(2): a,t=t,a
        multi.append((session,int(g.label.iloc[0]),int(donor),a,t))
    found=pd.DataFrame(multi,columns=["session","label","donor","anchor","target"])
    groups=[]
    for _,g in found.groupby(["session","label"]):
        order=rng.permutation(g.index)
        groups.extend(order[:len(order)//n*n].reshape(-1,n))
    if not groups: raise ValueError("No matched real update groups")
    groups=np.array(groups)
    retained=found.loc[groups.ravel()]
    # Exclude nearby singleton sources in either anchor orientation, including outer test anchors.
    excluded=meta.loc[retained[["anchor","target"]].to_numpy().ravel()]
    background=[]
    for (session,label),g in meta.loc[single].groupby(["session","label"]):
        ts=np.sort(excluded.loc[excluded.session==session,"second"].to_numpy())
        if len(ts):
            z=g.second.to_numpy()
            right=np.searchsorted(ts,z)
            distance=np.minimum(abs(ts[np.minimum(right,len(ts)-1)]-z),abs(ts[np.maximum(right-1,0)]-z))
            g=g.iloc[np.flatnonzero(distance>30)]
        bg=rng.choice(g.index,min(40,len(g)),replace=False)
        background.extend(bg)
    return found,groups,np.asarray(background,int)


def matrices(features,meta,train,test,wifi,columns=("wifi",)):
    if not wifi:return features[train],features[test]
    encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    a=encoder.fit_transform(meta.iloc[train][list(columns)])
    b=encoder.transform(meta.iloc[test][list(columns)])
    return np.column_stack([features[train],a]),np.column_stack([features[test],b])


def predict_seeds(train_x,train_y,test_x):
    pred=[]
    for seed in SEEDS:
        clf=ExtraTreesClassifier(n_estimators=8,max_features="sqrt",criterion="entropy",class_weight="balanced",random_state=seed)
        pred.append(clf.fit(train_x,train_y).predict(test_x))
    return np.array(pred,dtype=np.int8)


def paired(meta,x,y,found,groups,bg,exposure):
    anchors=found.anchor.to_numpy()[groups]
    targets=found.target.to_numpy()[groups].ravel()
    side=np.tile([0,1],len(groups))
    predictions=np.full((2,3,2,len(SEEDS),len(targets)),-1,np.int8)
    for arm in (0,1):
        train=np.r_[bg,anchors[:,arm]]
        mask=side==arm
        train_ids=set(zip(meta.session.iloc[train],meta.donor.iloc[train]))
        match=np.array([k in train_ids for k in zip(meta.session.iloc[targets],meta.donor.iloc[targets])])
        np.testing.assert_array_equal(mask,match)
        same_value=meta.wifi.iloc[targets].isin(meta.wifi.iloc[train]).to_numpy()
        for seen,keep in (("seen",mask),("unseen",~mask)):
            exposure.append((arm,seen,int(keep.sum()),int(match[keep].sum()),int(same_value[keep].sum())))
        for wifi in (0,1):
            for m in range(3):
                tr,te=matrices(x[:,m],meta,train,targets,wifi)
                p=predict_seeds(tr,y[train],te)
                predictions[wifi,m,0][:,mask]=p[:,mask]
                predictions[wifi,m,1][:,~mask]=p[:,~mask]
    assert predictions.min()>=0
    return targets,predictions


def experiment(cache,cohort):
    out=HERE/cohort
    out.mkdir(exist_ok=True)
    meta,x,coverage=(preview if cohort=="hips" else challenge)(cache)
    meta.label=meta.label.astype(int)
    y=meta.label.to_numpy()
    assert np.isfinite(x).all()
    found,groups,bg=prepare(meta,2)
    exposure=[]
    target,p=paired(meta,x,y,found,groups,bg,exposure)
    classes=np.unique(y[target]);sessions=meta.session.iloc[target].to_numpy()
    scores=[]
    for wifi,m,side,k in np.ndindex(p.shape[:-1]):
        scores.append((wifi,NAMES[m],("seen","unseen")[side],k+1,score(y[target],p[wifi,m,side,k],classes)))
    df=pd.DataFrame(scores,columns=["wifi","representation","exposure","seed","f1_pct"])
    df.to_csv(out/"scores.csv",index=False)
    cells=df.groupby(["wifi","exposure","representation"]).f1_pct.mean().unstack()
    cells["rms_minus_published"]=cells.rms-cells.published
    cells.to_csv(out/"cells.csv")
    pd.DataFrame(exposure,columns=["arm","condition","windows","true_shared_updates","identical_wifi_values"]).to_csv(out/"exposure.csv",index=False)
    pd.DataFrame(coverage,columns=["session","label_seconds","mapped_seconds","usable"]).to_csv(out/"coverage.csv",index=False)
    sec=meta.second.to_numpy(); donor=meta.donor.to_numpy().astype(int)
    gap=np.abs(sec[found.anchor.to_numpy()[groups.ravel()]]-sec[target])
    index=pd.DataFrame({"session":sessions,"label":y[target],"update_age_seconds":sec[target]-donor[target],
                        "anchor_target_seconds":gap,"pair":np.repeat(np.arange(len(groups)),2)})
    index.to_csv(out/"test_support.csv",index=False)
    np.savez_compressed(out/"paired_predictions.npz",predictions=p,truth=y[target])
    loo=[]
    for session in sorted(set(sessions)):
        keep=sessions!=session
        labels=np.unique(y[target][keep])
        for wifi in (0,1):
            effects=[]
            for side in (0,1):
                a=np.mean([score(y[target][keep],z[keep],labels) for z in p[wifi,2,side]])
                b=np.mean([score(y[target][keep],z[keep],labels) for z in p[wifi,0,side]])
                effects.append(a-b)
            loo.append((session,wifi,*effects,effects[0]-effects[1]))
    pd.DataFrame(loo,columns=["omitted_session","wifi","seen_gain","unseen_gain","shift"]).to_csv(out/"leave_day_out.csv",index=False)
    print(cohort,"pairs/bg/classes",len(groups),len(bg),classes,"\n",cells,flush=True)
    found,groups,bg=prepare(meta,3)
    choices=[];outer_preds=[];truth=[];info=[]
    a,t=found.anchor.to_numpy(),found.target.to_numpy()
    for fold in range(3):
        inside=groups[:,[(fold+1)%3,(fold+2)%3]]
        outer=groups[:,fold]
        inner,q=paired(meta,x,y,found,inside,bg,[])
        take=np.column_stack([a[outer],t[outer]]).ravel()
        train=np.r_[bg,a[inside.ravel()],t[inside.ravel()]]
        keys=lambda idx:set(zip(meta.session.iloc[idx],meta.donor.iloc[idx]))
        assert keys(train).isdisjoint(keys(take))
        labels=np.unique(y[inner])
        assert set(labels)==set(y[take])
        policies=np.empty((2,5,len(SEEDS),len(take)),np.int8)
        for wifi in (0,1):
            inner_scores=np.array([[np.mean([score(y[inner],z,labels) for z in q[wifi,m,side]]) for side in (0,1)] for m in range(3)])
            picks=inner_scores.argmax(axis=0)
            for m in range(3):
                tr,te=matrices(x[:,m],meta,train,take,wifi)
                policies[wifi,m]=predict_seeds(tr,y[train],te)
            for side,chosen in enumerate(picks):
                choices.append((fold,wifi,("seen","unseen")[side],NAMES[chosen],*inner_scores[:,side]))
                policies[wifi,3+side]=policies[wifi,chosen]
        outer_preds.append(policies);truth.extend(y[take])
        info.extend(zip([fold]*len(take),meta.session.iloc[take],y[take]))
    pp=np.concatenate(outer_preds,axis=-1);truth=np.array(truth)
    ns=(*NAMES,"select_seen","select_unseen")
    summ=[(wifi,name,np.mean([score(truth,zz,np.unique(truth)) for zz in pp[wifi,i]])) for wifi in (0,1) for i,name in enumerate(ns)]
    pd.DataFrame(summ,columns=["wifi","policy","f1_pct"]).to_csv(out/"outer_scores.csv",index=False)
    pd.DataFrame(choices,columns=["fold","wifi","exposure","choice",*NAMES]).to_csv(out/"choices.csv",index=False)
    pd.DataFrame(info,columns=["fold","session","label"]).to_csv(out/"outer_index.csv",index=False)
    np.savez_compressed(out/"outer_predictions.npz",predictions=pp,truth=truth)
    print(cohort,"triplets",len(groups),"outer",summ,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path);parser.add_argument("cohort",choices=["hips","radio"])
    args=parser.parse_args()
    with threadpool_limits(limits=1):experiment(args.cache,args.cohort)

