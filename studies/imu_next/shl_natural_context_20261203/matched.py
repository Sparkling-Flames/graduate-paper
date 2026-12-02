"""Use actual preceding/following observations equally distant from the same test second."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiment import HERE,NAMES,SEEDS,matrices,predict_seeds,score
from sources import preview,challenge
from reference_check import verify as read_public_fields


def run(cache,cohort,all_fields=False):
    meta,x,_=(preview if cohort=="hips" else challenge)(cache)
    columns=["wifi"]
    if all_fields:
        contexts=[]
        read_public_fields(cache,cohort,contexts)
        values=pd.concat(contexts).reindex(pd.MultiIndex.from_frame(meta[["session","second"]]))
        assert not values.isna().any().any()
        np.testing.assert_array_equal(values.BSSID.to_numpy(),("V:"+meta.wifi).to_numpy())
        columns=list(values.columns)
        meta[columns]=values.to_numpy()
    y=meta.label.to_numpy(dtype=int)
    triples=[]
    rng=np.random.default_rng(1203)
    for _,g in meta.groupby("session"):
        time=g.set_index("second")
        seconds=g.second.to_numpy()
        a=time.index.get_indexer(seconds-1);b=time.index.get_indexer(seconds+1)
        for i in np.flatnonzero((a>=0)&(b>=0)):
            ix=g.index.to_numpy()[[a[i],i,b[i]]]
            l,t,r=ix
            if not y[l]==y[t]==y[r]:continue
            left=meta.donor.at[l]==meta.donor.at[t]
            right=meta.donor.at[r]==meta.donor.at[t]
            if left==right:continue
            triples.append((l,t,r) if left else (r,t,l))
    triple=np.array(triples)
    keep=[];used=set()
    for t in rng.permutation(triple):
        keys=set(zip(meta.session.iloc[t],meta.donor.iloc[t]))
        if keys & used:continue
        used.update(keys);keep.append(t)
    same,target,other=np.asarray(keep).T
    bg=[]
    count=meta.groupby(["session","donor"]).label.transform("size")
    for (day,cls),g in meta[count.eq(1)].groupby(["session","label"]):
        g=g.loc[[((day,k) not in used) for k in g.donor]]
        ts=np.sort(meta.loc[target].query("session == @day").second.to_numpy())
        if len(ts):
            v=g.second.to_numpy();right=np.searchsorted(ts,v)
            dist=np.minimum(abs(v-ts[np.minimum(right,len(ts)-1)]),abs(v-ts[np.maximum(0,right-1)]))
            g=g.iloc[np.flatnonzero(dist>30)]
        bg.extend(rng.choice(g.index,min(40,len(g)),replace=False))
    bg=np.asarray(bg,int)
    arm=np.zeros(len(target),int)
    index=meta.loc[target,["session","label"]].reset_index(drop=True)
    for _,g in index.groupby(["session","label"]):
        ids=rng.permutation(g.index);arm[ids]=(np.arange(len(ids))+rng.integers(2))%2
    assert np.all(abs(meta.second.to_numpy()[target]-meta.second.to_numpy()[same])==1)
    assert np.all(abs(meta.second.to_numpy()[target]-meta.second.to_numpy()[other])==1)
    p=np.full((2,3,2,len(SEEDS),len(target)),-1,np.int8)
    swapped=meta.copy()
    swapped.loc[target,columns]=meta[columns].to_numpy()[other]
    alt=np.full_like(p,-1)
    for a in range(2):
        take=arm==a;train=np.r_[bg,np.where(take,same,other)]
        assert not set(train)&set(target)
        seen=set(zip(meta.session.iloc[train],meta.donor.iloc[train]))
        np.testing.assert_array_equal(take,[v in seen for v in zip(meta.session.iloc[target],meta.donor.iloc[target])])
        for wifi in (0,1):
            for m in range(3):
                tr,te=matrices(x[:,m],meta,train,target,wifi,columns)
                tr_alt,te_alt=matrices(x[:,m],swapped,train,target,wifi,columns)
                np.testing.assert_array_equal(tr,tr_alt)
                base,substitute=np.split(predict_seeds(tr,y[train],np.vstack([te,te_alt])),2,axis=1)
                for side,mask in enumerate((take,~take)):
                    p[wifi,m,side][:,mask]=base[:,mask]
                    alt[wifi,m,side][:,mask]=substitute[:,mask]
    assert p.min()>=0
    out=HERE/cohort
    if all_fields:
        with np.load(out/"matched_predictions.npz") as earlier:
            np.testing.assert_array_equal(p[0],earlier["predictions"][0])
            np.testing.assert_array_equal(y[target],earlier["truth"])
        out=out/"wifi_six"
        out.mkdir(exist_ok=True)
    index["different_update_same_value"]=(meta[columns].to_numpy()[other]==meta[columns].to_numpy()[target]).all(axis=1)
    index["same_is_earlier"]=meta.second.to_numpy()[same]<meta.second.to_numpy()[target]
    equal=index.different_update_same_value.to_numpy()
    assert np.array_equal(p[...,equal],alt[...,equal]) and np.array_equal(p[0],alt[0])
    if (out/"matched_predictions.npz").exists():
        with np.load(out/"matched_predictions.npz") as earlier:
            np.testing.assert_array_equal(earlier["predictions"],p)
    np.savez_compressed(out/"fixed_substitution.npz",truth=y[target],predictions=alt)
    sub=[]
    labels=np.unique(y[target])
    for m,side in np.ndindex(3,2):
        diff=p[1,m,side]!=alt[1,m,side]
        sub.append((NAMES[m],("seen","unseen")[side],len(target),len(target)-int(equal.sum()),
                    int(diff.sum()),int(diff.any(axis=0).sum()),
                    np.mean([score(y[target],z,labels) for z in p[1,m,side]]),
                    np.mean([score(y[target],z,labels) for z in alt[1,m,side]])))
    pd.DataFrame(sub,columns=["mode","exposure","targets","different_values","changed_predictions_all_seeds",
                              "affected_unique_targets","original_f1","substituted_f1"]).to_csv(out/"fixed_substitution.csv",index=False)
    index.to_csv(out/"matched_support.csv",index=False)
    np.savez_compressed(out/"matched_predictions.npz",truth=y[target],predictions=p)
    result=[]
    for wifi,m,side in np.ndindex(p.shape[:3]):
        v=np.mean([score(y[target],z,np.unique(y[target])) for z in p[wifi,m,side]])
        result.append((wifi,NAMES[m],("seen","unseen")[side],v))
    df=pd.DataFrame(result,columns=["wifi","representation","exposure","f1_pct"])
    df=df.pivot(index=["wifi","exposure"],columns="representation",values="f1_pct")
    df["rms_minus_published"]=df.rms-df.published
    df.to_csv(out/"matched_cells.csv")
    print(cohort,len(target),len(bg),index.different_update_same_value.sum(),np.unique(y[target]),df,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("cohort",choices=["hips","radio"])
    parser.add_argument("--six-fields",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.cache,args.cohort,args.six_fields)
