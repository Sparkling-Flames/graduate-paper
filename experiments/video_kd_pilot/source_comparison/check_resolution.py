"""Exploratory same-resolution positive/negative comparisons on the 199 RLVS clips."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

out = Path(__file__).resolve().parent
m = pd.read_csv(out/"manifest.csv").query("dataset=='rlvs_full'")
test = m[m.split=="new_test"].set_index("clip")
train = m[m.split=="train"]
positive = test.label.to_numpy()==1
dims = test[["width","height"]].to_numpy()
same = (dims[positive,None,:]==dims[~positive][None,:,:]).all(axis=2)


def auc_row(method,seed,mapping,score):
    delta = score[positive,None]-score[~positive][None,:]
    concord = (delta>0)+.5*(delta==0)
    return dict(method=method,seed=seed,mapping=mapping,all_auc=concord.mean(),
                same_resolution_auc=concord[same].mean(),different_resolution_auc=concord[~same].mean(),
                same_pairs=same.sum(),total_pairs=same.size)


def features(g):
    return np.c_[g.width,g.height,g.width/g.height,g.decoded_frames]


clf = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
clf.fit(features(train),train.label)
rows = [auc_row("metadata",-1,0,clf.predict_proba(features(test))[:,1])]
pred = pd.read_csv(out/"predictions.csv").query("source=='rlvs_full' and target=='rlvs_full'")
for (method,seed,mapping),g in pred.groupby(["method","seed","mapping"]):
    ordered = g.set_index("clip").loc[test.index]
    assert ordered.label.equals(test.label)
    rows.append(auc_row(method,seed,mapping,ordered.p_positive.to_numpy()))
pd.DataFrame(rows).to_csv(out/"resolution_scores.csv",index=False)
