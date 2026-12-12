"""Retrospective nested evaluation on disjoint third recordings within person and class."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fixed_train_audio_20261202.experiment import inputs, window_values, bootstrap_curve
from extract import feature_function, stem
from review import fit_predict

MODES=("native","common_g","rms")
SEEDS=range(1,21)


def prepare(cache):
    meta, acc, _, latitude, _, _ = inputs(cache)
    eligible=np.isfinite(acc["native"]).all(axis=1)
    meta=meta.loc[eligible].copy().reset_index(drop=True)
    acc={k:v[eligible] for k,v in acc.items()}
    sample=pd.read_csv(cache/"attoumi_sample.csv")
    extract=feature_function(cache)
    rms=np.empty_like(acc["native"])
    audio=np.empty((len(meta),52))
    for rec,frame in meta.groupby("record"):
        row=sample.iloc[rec]
        key=stem(row.person,row.timestamp)
        raw=np.loadtxt(cache/"attoumi_raw"/(key+"_acc.dat"))
        with np.load(cache/"attoumi_features"/(key+".npz")) as f:
            audio[frame.index]=f["mfcc"]
        for i,slot in frame.win.items():
            v=window_values(raw,slot)
            magnitude=np.sqrt(np.mean(v**2))
            assert magnitude>0
            rms[i]=extract(pd.DataFrame(v/magnitude,columns=["X","Y","Z"]),0,80).iloc[0]
    acc["rms"]=rms
    x={k:np.column_stack([acc[k],audio,latitude[eligible]]) for k in MODES}
    assert all(np.isfinite(v).all() for v in x.values())
    recs=meta.drop_duplicates("record")
    rng=np.random.default_rng(1203)
    groups=[]; anchors={}
    assert (meta.groupby("record").win.nunique()==3).all()
    for _,frame in recs.groupby(["person","label"],sort=True):
        assert len(frame)<=3
        if len(frame)==3:
            triple=rng.permutation(np.sort(frame.record.to_numpy()))
            groups.append(triple)
            slot=rng.integers(3)
            anchors.update({r:slot for r in triple})
    groups=np.array(groups)
    background=~meta.record.isin(groups.ravel()).to_numpy()
    anchor=meta.win.eq(meta.record.map(anchors)).to_numpy()
    y,labels=pd.factorize(meta.label,sort=True)
    return meta,x,groups,background,anchor,y,labels


def run(cache):
    meta,x,groups,background,anchor,y,labels=prepare(cache)
    classes=np.arange(len(labels))
    def macro(indices,p):
        return 100*f1_score(y[indices],p,labels=classes,average="macro",zero_division=0)
    outer_preds=np.full((len(MODES),len(SEEDS),len(meta)),-1,np.int8)
    chosen_preds=np.full((2,len(SEEDS),len(meta)),-1,np.int8)
    fold_scores=[]; choices=[]
    for fold in range(3):
        masks=[meta.record.isin(groups[:,(fold+j)%3]).to_numpy() for j in range(3)]
        outer,left,right=masks
        inner=np.flatnonzero((left|right)&~anchor)
        finaltrain=np.flatnonzero(~outer); target=np.flatnonzero(outer)
        assert set(meta.record.iloc[finaltrain]).isdisjoint(meta.record.iloc[target])
        assert len(np.unique(y[target]))==len(labels)==15
        inside=np.empty((len(MODES),2,len(SEEDS)))
        for m,mode in enumerate(MODES):
            for k,seed in enumerate(SEEDS):
                seen_pred=np.full(len(inner),-1,int);other_pred=seen_pred.copy()
                for exposed in (left,right):
                    train=np.flatnonzero(background|(exposed&anchor))
                    assert set(meta.record.iloc[target]).isdisjoint(meta.record.iloc[train])
                    p=fit_predict(x[mode],y,train,inner,seed)
                    same=exposed[inner]
                    seen_pred[same]=p[same];other_pred[~same]=p[~same]
                assert min(seen_pred.min(),other_pred.min())>=0
                inside[m,:,k]=[macro(inner,seen_pred),macro(inner,other_pred)]
        picks=inside.mean(axis=2).argmax(axis=0)
        for side,choice in zip(("same","other"),picks):
            choices.append((fold,side,MODES[choice],len(inner),len(target)))
        for m,mode in enumerate(MODES):
            for k,seed in enumerate(SEEDS):
                p=fit_predict(x[mode],y,finaltrain,target,seed)
                outer_preds[m,k,target]=p
                for side in np.flatnonzero(picks==m):
                    chosen_preds[side,k,target]=p
                fold_scores.append((fold,mode,seed,*inside[m,:,k],macro(target,p)))
        print("fold",fold,"picks",[MODES[j] for j in picks],flush=True)
    ids=np.flatnonzero(~background)
    pred=np.concatenate([outer_preds[:,:,ids],chosen_preds[:,:,ids]])
    assert pred.min()>=0
    people,person=np.unique(meta.person.iloc[ids],return_inverse=True)
    weights=np.random.default_rng(2718).multinomial(len(people),np.full(len(people),1/len(people)),size=2000)
    names=(*MODES,"select_same","select_other")
    scores=[]; curves=[]
    for name,arr in zip(names,pred):
        scores.append(np.mean([macro(ids,p) for p in arr]))
        curves.append(100*np.mean([bootstrap_curve(y[ids],p,person,weights,len(labels)) for p in arr],axis=0))
    effects=[]
    for j in (3,4):
        for l in (0,1,2,3):
            if j==l:continue
            bounds=np.percentile(curves[j]-curves[l],[2.5,97.5])
            effects.append((names[j],names[l],scores[j]-scores[l],*bounds))
    pd.DataFrame(choices,columns=["fold","validation","choice","inner_windows","outer_windows"]).to_csv(HERE/"choices.csv",index=False)
    pd.DataFrame(fold_scores,columns=["fold","mode","seed","inner_same_pct","inner_other_pct","outer_pct"]).to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(zip(names,scores),columns=["policy","outer_macro_f1_pct"]).to_csv(HERE/"pooled.csv",index=False)
    pd.DataFrame(effects,columns=["policy","comparison","delta_pp","low_pp","high_pp"]).to_csv(HERE/"effects.csv",index=False)
    fold_of={int(r):fold for fold in range(3) for r in groups[:,fold]}
    pd.DataFrame({"record":pd.factorize(meta.record.iloc[ids])[0], "person":person,
                  "class_id":y[ids], "window":meta.win.iloc[ids].to_numpy(),
                  "outer_fold":meta.record.iloc[ids].map(fold_of).to_numpy()}).to_csv(
                      HERE/"test_index.csv",index=False)
    np.savez_compressed(HERE/"outer_predictions.npz",predictions=pred,truth=y[ids],person=person,
                        record=pd.factorize(meta.record.iloc[ids])[0], label_names=np.asarray(labels,dtype=str))
    print("people/triplets/test_windows/background_windows:",len(people),len(groups),len(ids),background.sum(),"scores",scores,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
