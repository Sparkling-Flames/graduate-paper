"""Can acquisition timing identify activities or individual phones across wearers?"""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
CLASSES = {"stand", "sit", "walk", "bike", "stairsup", "stairsdown"}


def extract():
    rows = []
    with ZipFile(DATA / "HHAR_activity.zip") as archive:
        with archive.open("Activity recognition exp/Phones_accelerometer.csv") as file:
            for chunk in pd.read_csv(file, chunksize=250000):
                chunk["bin"] = chunk.Creation_Time // 5_000_000_000
                for (user, phone, interval), g in chunk.groupby(["User", "Device", "bin"], sort=False):
                    label = g["gt"].iloc[0]
                    if label not in CLASSES or not g["gt"].eq(label).all() or len(g) < 40:
                        continue
                    t = np.sort(g.Creation_Time.to_numpy())
                    dt = np.diff(t) / 1e6
                    if t[-1] - t[0] < 4.8e9 or dt.max() > 250:
                        continue
                    timing = [len(g), dt.mean(), dt.std(), *np.quantile(dt, [0,.1,.25,.5,.75,.9,1])]
                    x = g[["x","y","z"]].to_numpy()
                    v = np.column_stack([x, np.linalg.norm(x,axis=1)])
                    motion = np.concatenate([v.mean(0),v.std(0),np.ptp(v,axis=0)])
                    rows.append([user, phone, interval, label, *timing, *motion])
    names = ["user","phone","bin","activity",*[f"t{i}" for i in range(10)],*[f"m{i}" for i in range(12)]]
    d = pd.DataFrame(rows, columns=names)
    assert not d.duplicated(["user","phone","bin"]).any()
    return d


def evaluate(data):
    rows = []
    for unit, g in [("all",data), *data.groupby("phone"), *data.groupby(data.phone.str.rsplit("_",n=1).str[0])]:
        target = "activity" if unit == "all" or "_" in unit else "phone"
        classes = set(g[target])
        if len(classes) != (6 if target == "activity" else 2):
            continue
        for user in sorted(g.user.unique()):
            tr, te = g[g.user!=user], g[g.user==user]
            if set(te[target]) != classes or set(tr[target]) != classes:
                continue
            for view, prefix in [("timing","t"),("motion","m")]:
                cols = [c for c in g if c.startswith(prefix) and c[1:].isdigit()]
                model = RandomForestClassifier(n_estimators=60, min_samples_leaf=4,
                           class_weight="balanced_subsample", random_state=271, n_jobs=4)
                model.fit(tr[cols],tr[target])
                pred = model.predict(te[cols])
                rows.append((unit,target,user,view,len(te),balanced_accuracy_score(te[target],pred)))
    return pd.DataFrame(rows,columns=["unit","target","user","features","windows","balanced_accuracy"])


if __name__ == "__main__":
    data = extract()
    scores = evaluate(data)
    scores.to_csv(HERE/"hhar_folds.csv",index=False)
    print(scores.groupby(["target","unit","features"]).balanced_accuracy.mean().unstack())
