"""Paired Kinect endpoints and training-only mirror calibration."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesClassifier

from run import HERE, PAIRS, SIGN, extract, mixed_training_order


def skeleton(path):
    events = pd.read_csv(HERE/"inventory.csv").query("eligible")
    rows = []
    with ZipFile(path) as archive:
        files = {Path(name).name:name for name in archive.namelist()}
        for r in events.itertuples():
            key = f"a{r.action}_s{r.person}_t{r.trial}_skeleton.mat"
            if key not in files:
                continue
            joints = loadmat(archive.open(files[key]))["d_skel"]
            assert joints.shape[:2] == (20,3)
            if joints.shape[2] < 8 or not np.isfinite(joints[[3,8,11]]).all():
                continue
            for segment, traj in [("hip", joints[3].T),("hand_relative", (joints[11]-joints[8]).T)]:
                smoothed = median_filter(traj,size=(3,1),mode="nearest")
                path_points = np.vstack([smoothed[:3].mean(0),smoothed[3:-3],smoothed[-3:].mean(0)])
                delta = path_points[-1] - path_points[0]
                chord = np.linalg.norm(delta)
                length = np.linalg.norm(np.diff(path_points,axis=0),axis=1).sum()
                radius = np.linalg.norm(path_points-path_points[0],axis=1).max()
                rows.append((r.action,r.person,r.trial,len(traj),segment,delta[1],chord,length,
                             chord/length if length else np.nan, chord/radius if radius else np.nan))
    table = pd.DataFrame(rows,columns=["action","person","trial","frames","segment","delta_y",
                                      "displacement","path","displacement_over_path","displacement_over_radius"])
    table.to_csv(HERE/"skeleton_events.csv",index=False)
    metrics = list(table.columns[5:])
    med = table.groupby(["segment","action","person"])[metrics].median()
    med.to_csv(HERE/"skeleton_people.csv")
    summary = med.groupby(["segment","action"]).agg(["min","median","max"])
    summary.columns = ["_".join(c) for c in summary]
    summary.to_csv(HERE/"skeleton_summary.csv")


def augment(x,mode):
    if mode == "physical":
        return x[:,::-1]*SIGN
    signs = np.ones(3)
    signs["xyz".index(mode)] = -1
    return x*np.r_[signs,-signs]


def mirror_fold(first,held,actions,people,trials,x):
    select = (actions == first)|(actions == first+1)
    test = np.flatnonzero(select & (people == held))
    train = np.flatnonzero(select & (people != held))
    outcomes = []
    modes = ["physical","x","y","z"]

    def apply(ref,seed,budget,method,choice,bank,y,centroid_scale=None):
        if centroid_scale is None:
            fit = ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
            pred = fit.fit(bank.reshape(len(bank),-1),y).predict(x[test].reshape(len(test),-1))
        else:
            centers = np.stack([bank[y == v].mean(0) for v in [0,1]])
            distance = np.mean(((x[test,None]-centers[None])/centroid_scale)**2,axis=(2,3))
            pred = np.argmin(distance,axis=1)
        for j in [0,1]:
            true = actions[test]==first+j
            outcomes.append((PAIRS[first],first,held,first+ref,seed,budget,method,choice,first+j,
                             int(true.sum()),int((pred[true] == j).sum())))

    for ref in [0,1]:
        base = train[actions[train] == first+ref]
        lookup = {(people[i],trials[i]):i for i in train[actions[train] != first+ref]}
        matched = np.array([i for i in base if (people[i],trials[i]) in lookup],int)
        y = np.repeat([ref,1-ref],len(base))
        for mode in modes:
            apply(ref,0,0,"fixed",mode,np.concatenate([x[base],augment(x[base],mode)]),y)
        for seed in [17,29,43]:
            order = mixed_training_order(matched,people,seed)
            for budget in [1,2]:
                opp = [lookup[(people[i],trials[i])] for i in order[:budget]]
                remaining = np.array([i for i in base if i not in order[:budget]])
                source = x[remaining]
                scale = np.maximum(source.std(axis=(0,1)),np.finfo(float).eps)
                errors = [np.mean(((x[opp]-augment(source,m).mean(0))/scale)**2) for m in modes]
                choice = modes[int(np.argmin(errors))]
                selected = np.r_[remaining,opp]
                bank = x[selected]
                label = actions[selected]-first
                assert len(bank)==len(base)
                apply(ref,seed,budget,"real_centroid","none",bank,label,scale)
                for method,mode in [("selected_aug",choice),("fixed_aug","physical")]:
                    apply(ref,seed,budget,method,mode,np.concatenate([bank,augment(bank,mode)]),np.r_[label,1-label])
    return outcomes


def mirror(path,jobs):
    a,p,t,x = extract(path)
    result = Parallel(n_jobs=jobs)(delayed(mirror_fold)(f,h,a,p,t,x) for f in PAIRS for h in np.unique(p))
    df = pd.DataFrame([r for fold in result for r in fold],columns=[
        "pair","first","held","source","seed","n_opposite_real","method","choice","target","test","correct"])
    df.to_csv(HERE/"mirror_folds.csv",index=False)
    df["fixed_choice"] = np.where(df.method == "fixed",df.choice,"varies_or_na")
    df.groupby(["pair","source","seed","n_opposite_real","method","fixed_choice","target"])[["test","correct"]].sum().to_csv(HERE/"mirror_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis",choices=["mirror","skeleton"])
    parser.add_argument("archive",type=Path)
    parser.add_argument("--jobs",default=4,type=int)
    args = parser.parse_args()
    if args.analysis == "mirror":
        mirror(args.archive,args.jobs)
    else:
        skeleton(args.archive)
