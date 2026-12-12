"""Two-cohort time-order controls with fixed unsupervised spherical prototypes."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiment"))
from event_visibility import DATA, records, targets

TRUTHS = ["majority", "center", "any_transition"]


def split_people():
    with ZipFile(DATA / "HAPT_source.zip") as archive:
        hapt = {part.lower(): set(np.loadtxt(archive.open(f"{part}/subject_id_{part.lower()}.txt"), dtype=int))
                for part in ["Train", "Test"]}
    fog = np.random.default_rng(117).permutation(np.arange(1, 23))
    return {"HAPT": hapt, "FoG-STAR": {"train": set(fog[:8]), "test": set(fog[12:])}}


def make_windows():
    people = split_people()
    meta, features = [], []
    for ds, person, rec, hz, y, x in records(with_signal=True):
        split = next((p for p, ids in people[ds].items() if person in ids), None)
        if not split:
            continue
        width = hz * 3
        n = len(y) // width
        if n == 0:
            continue
        windows = x[:n*width].reshape(n, width, 6)
        labels = y[:n*width].reshape(n, width)
        valid = np.isfinite(windows).all(axis=(1, 2))
        f = np.fft.rfftfreq(width, 1/hz)
        w = windows[valid]
        if not len(w):
            continue
        power = np.abs(np.fft.rfft((w-w.mean(1, keepdims=True))*np.hanning(width)[None, :, None], axis=1))**2/width**2
        fm = np.column_stack([w.mean(1), w.std(1), np.sqrt((np.diff(w, axis=1)**2).mean(1)),
                              np.log1p(power[:, (f >= 1/3) & (f < 2)].sum(1)),
                              np.log1p(power[:, (f >= 2) & (f < 8)].sum(1))])
        run = np.cumsum(~valid)
        for i, v in zip(np.flatnonzero(valid), fm):
            label = labels[i]
            majority = int(np.bincount(label).argmax())
            positive = np.isin(label, targets(ds))
            meta.append((ds, person, rec, i, run[i], split, np.all(label>0), majority,
                         majority in targets(ds), positive[width//2], positive.any()))
            features.append(v)
    cols = ["dataset","person","record","window","run","split","fully_known","native_majority", *TRUTHS]
    return pd.DataFrame(meta, columns=cols), np.stack(features)


def prototypes(train, X):
    scale = StandardScaler().fit(X[train])
    x = normalize(scale.transform(X))
    centers, _ = kmeans_plusplus(x[train], n_clusters=16, random_state=271)
    for _ in range(150):
        assignment = (x[train] @ centers.T).argmax(axis=1)
        update = centers.copy()
        for j in range(len(centers)):
            members = x[train][assignment == j]
            if len(members):
                update[j] = members.sum(axis=0)
        update = normalize(update)
        if np.max(np.abs(update-centers)) < 1e-7:
            break
        centers = update
    cosines = x @ centers.T
    return cosines.argmax(1), 1-cosines.max(1)


def diversity(a):
    n = len(a)
    loc = np.arange(n)[:, None] + np.arange(-2, 3)
    ok = (loc>=0) & (loc<n)
    vals = np.where(ok, a[np.clip(loc, 0, n-1)], -1)
    vals.sort(axis=1)
    k = (vals[:, 0]>=0).astype(int) + ((np.diff(vals, axis=1)!=0)&(vals[:,1:]>=0)).sum(axis=1)
    return k / ok.sum(1)


def metrics(y, score):
    if y.nunique() < 2:
        return np.nan, np.nan
    return roc_auc_score(y, score), average_precision_score(y, score)


def score_sets(ds, g, scores, name, repeat, results, per_person):
    known = g.fully_known.to_numpy()
    for k in TRUTHS:
        yy = g.loc[known, k]
        auc, ap = metrics(yy, scores[known])
        results.append((ds,k,name,repeat,len(yy),int(yy.sum()),auc,ap))
        if repeat > 0:
            continue
        for user, grp in g[known].groupby("person"):
            auc, ap = metrics(grp[k], scores[grp.index])
            per_person.append((ds,k,name,repeat,user,len(grp),int(grp[k].sum()),auc,ap))


def run():
    all_data, all_x = make_windows()
    results, per_person, info, saved = [], [], [], []
    for ds, d in all_data.groupby("dataset"):
        x = all_x[d.index]
        train = d.split.eq("train").to_numpy()
        a, far = prototypes(train, x)
        eligible = train & d.fully_known.to_numpy()
        train_auc = roc_auc_score(d.loc[eligible,"majority"], far[eligible])
        sign = 1 if train_auc>=.5 else -1
        info.append((ds, sum(train), int(eligible.sum()), int((~train).sum()), train_auc, sign))
        g = d.loc[~train].copy().reset_index(drop=True)
        g["prototype"] = a[~train]
        g["distance_far"] = far[~train]
        g["distance_locked"] = sign*g.distance_far
        ids = [part.index.to_numpy() for _,part in g.groupby(["person","record","run"], sort=False)]
        proto = g.prototype.to_numpy()
        labels = g.native_majority.to_numpy()
        groups = [[np.flatnonzero(labels[idx]==c) for c in np.unique(labels[idx])] for idx in ids]
        true = np.empty(len(g))
        for idx in ids:
            assert np.all(np.diff(g.window.to_numpy()[idx])==1)
            true[idx] = diversity(proto[idx])
        g["diversity_true"] = true
        for name in ["distance_far","distance_locked","diversity_true"]:
            score_sets(ds,g,g[name].to_numpy(),name,-1,results,per_person)
        for repeat in range(100):
            rng = np.random.default_rng(271+repeat)
            perm = np.empty(len(g))
            conditional = np.empty(len(g))
            for idx, strata in zip(ids, groups):
                order = rng.permutation(len(idx))
                perm[idx[order]] = diversity(proto[idx[order]])
                surrogate = proto[idx].copy()
                for stratum in strata:
                    surrogate[stratum] = rng.permutation(surrogate[stratum])
                conditional[idx] = diversity(surrogate)
            for name, vector in [("permuted_rows",perm),("permuted_within_label",conditional)]:
                score_sets(ds,g,vector,name,repeat,results,per_person)
        saved.append(g)
    cols=["dataset","truth","method","repeat","windows","positives","AUROC","AP"]
    out=pd.DataFrame(results,columns=cols)
    out.to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(per_person,columns=cols[:4]+["person"]+cols[4:]).to_csv(HERE/"person_scores.csv",index=False)
    pd.DataFrame(info,columns=["dataset","training_signal_windows","training_scored_windows","test_signal_windows",
                               "train_far_auc_majority","distance_sign"]).to_csv(HERE/"training.csv",index=False)
    pd.concat(saved).to_csv(HERE/"test_windows.csv.gz",index=False)
    print(out.groupby(["dataset","truth","method"])[["AUROC","AP"]].median().round(4).to_string())


if __name__=="__main__":
    assert np.allclose(diversity(np.array([1,1,1,2,3])), [1/3,2/4,3/5,3/4,1])
    with threadpool_limits(limits=1):
        run()
