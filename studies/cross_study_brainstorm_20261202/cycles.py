"""Probe alignment ambiguity at a cadence estimated on preceding data."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

from compare import HERE, PAIRS
from test_pairs import stable_windows, joint, model


def similarity(a, b):
    a = a-a.mean(axis=1,keepdims=True)
    b = b-b.mean(axis=1,keepdims=True)
    return np.sum(a*b,axis=1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)


def run(archive):
    with ZipFile(archive) as z:
        meta,w,a,remote = stable_windows(z)
    saved = pd.read_csv(PAIRS / "predictions.csv.gz")
    pd.testing.assert_frame_equal(meta,saved[meta.columns],check_dtype=False)
    idx=np.flatnonzero(meta.activity.isin([4,5,7]) & meta.person.eq(meta.person.shift()) &
                       meta.bout.eq(meta.bout.shift()) & meta.bout.eq(meta.bout.shift(-1)) &
                       meta.person.eq(meta.person.shift(-1)) & np.isclose(meta.time-meta.time.shift(),4) &
                       np.isclose(meta.time.shift(-1)-meta.time,4))
    preceding = np.linalg.norm(a[idx-1], axis=2)
    lags = np.arange(8,29)
    scores = np.column_stack([similarity(preceding[:,:-lag], preceding[:,lag:]) for lag in lags])
    periods = lags[scores.argmax(axis=1)]
    stream = np.concatenate([a[idx],a[idx+1]],axis=1)
    true = joint(w,a)
    wrong = joint(w,a[remote])
    inputs = {"distant":wrong[idx]}
    corr = {"distant":similarity(np.linalg.norm(a[idx],axis=2), np.linalg.norm(a[remote[idx]],axis=2))}
    for name, multiple in [("half",.5),("one",1.),("one_and_half",1.5)]:
        shifts=np.floor(multiple*periods+.5).astype(int)
        shifted=stream[np.arange(len(idx))[:,None],shifts[:,None]+np.arange(80)]
        inputs[name]=joint(w[idx],shifted)
        corr[name]=similarity(np.linalg.norm(a[idx],axis=2),np.linalg.norm(shifted,axis=2))
    output=[]
    for person in np.unique(meta.person.iloc[idx]):
        train=meta.person.ne(person).to_numpy()
        clf=model().set_params(n_jobs=1).fit(np.vstack([true[train],wrong[train]]),np.repeat([1,0],train.sum()))
        subset=meta.person.iloc[idx].eq(person).to_numpy()
        test=idx[subset]
        p=clf.predict_proba(true[test])[:,1]
        np.testing.assert_allclose(p,saved.true_prob.iloc[test],atol=1e-12)
        for name,x in inputs.items():
            q=clf.predict_proba(x[subset])[:,1]
            if name=="distant":
                np.testing.assert_allclose(q,saved.false_prob.iloc[test],atol=1e-12)
            wins=(p>q)+.5*(p==q)
            output.extend(zip([person]*len(test),meta.activity.iloc[test],test,[name]*len(test),
                              periods[subset]/20,wins,corr[name][subset],p,q))
    data=pd.DataFrame(output,columns=["person","activity","window","offset","period_s","true_wins",
                                      "ankle_self_correlation","true_score","wrong_score"])
    for cols,file in [(["offset"],"cycles"),(["person","offset"],"cycles_people"),(["activity","offset"],"cycles_activity")]:
        grouped=data.groupby(cols)
        table=grouped[["true_wins","ankle_self_correlation","period_s","true_score","wrong_score"]].mean()
        table["windows"]=grouped.size()
        table["people"]=grouped.person.nunique()
        table.to_csv(HERE/(file+".csv"))
    print(data.groupby("offset").true_wins.agg(["size","mean"]))
    print(data.groupby(["activity","offset"]).true_wins.mean())


if __name__=="__main__":
    run(Path(sys.argv[1]))
