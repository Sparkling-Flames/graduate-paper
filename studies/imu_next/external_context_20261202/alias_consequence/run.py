"""Re-fit activity models after removing a verified training-side MotionSense copy."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "motionsense_split_audit_20261202"))
from audit import ARCHIVE_NAME, ALL_ACTIVITIES

SIT = "sit"
ALIAS_TRAIN = "sit_5/sub_1.csv"
ALIAS_TEST = "sit_13/sub_1.csv"
MATCHED_TRAIN = "sit_5/sub_21.csv"


def prepare(archive):
    rows, parts, inventory = [], [], []
    cols = [s + "." + axis for s in ("userAcceleration", "rotationRate", "gravity") for axis in "xyz"]
    angles = ["attitude.roll", "attitude.pitch", "attitude.yaw"]
    with ZipFile(archive) as z:
        for file in sorted(z.namelist()):
            m = ARCHIVE_NAME.fullmatch(file)
            if not m:
                continue
            activity, trial, person = m.groups()
            name = file.split("/", 1)[1]
            raw = pd.read_csv(z.open(file), usecols=cols + angles)
            length = len(raw)
            full = length // 150
            a = raw[cols + angles].iloc[:full*150].to_numpy().reshape(full, 150, 12)
            keep = np.isfinite(a).all(axis=(1,2))
            a = a[keep]
            x = np.concatenate([a[:,:,:9], np.sin(a[:,:,9:]), np.cos(a[:,:,9:])], axis=2)
            part = np.concatenate([fun(x, axis=1) for fun in (np.mean, np.std, np.min, np.max)], axis=1)
            assert part.shape == (int(keep.sum()), 60) and np.isfinite(part).all()
            parts.append(part)
            side = "test" if int(trial) > 10 else "train"
            rows.extend((name, activity, int(person), side, int(w)) for w in np.flatnonzero(keep))
            inventory.append((name, side, activity, int(person), length, length % 150,
                              full, int((~keep).sum()), int(keep.sum())))
    meta = pd.DataFrame(rows, columns=["file", "activity", "person", "split", "win"])
    inventory = pd.DataFrame(inventory, columns=["file","split","activity","person","raw_rows","tail_rows",
                                                 "complete_windows","nonfinite_windows","usable_windows"])
    assert len(inventory) == 360 and meta.person.nunique() == 24 and set(meta.activity) == ALL_ACTIVITIES
    assert inventory.groupby("split").raw_rows.sum().to_dict() == {"train":1081446, "test":331419}
    x = np.concatenate(parts)
    alias1 = x[meta.file.eq(ALIAS_TRAIN)]
    alias2 = x[meta.file.eq(ALIAS_TEST)]
    assert alias1.shape == alias2.shape == x[meta.file.eq(MATCHED_TRAIN)].shape == (68,60)
    np.testing.assert_array_equal(alias1,alias2)
    inventory.to_csv(HERE / "record_support.csv", index=False)
    return meta, x


def main(archive):
    meta, x = prepare(archive)
    y, names = pd.factorize(meta.activity, sort=True)
    test = np.flatnonzero(meta.split.eq("test"))
    full = meta.split.eq("train")
    subsets = {"all":np.flatnonzero(full), "remove_copy":np.flatnonzero(full & meta.file.ne(ALIAS_TRAIN)),
               "remove_other_sitting":np.flatnonzero(full & meta.file.ne(MATCHED_TRAIN))}
    records = meta.file.to_numpy()[test]
    truth = y[test]
    sitting = meta.activity.to_numpy()[test] == SIT
    groups = {"all":np.ones(len(test), bool), "copy":records == ALIAS_TEST,
              "other_sitting":sitting & (records != ALIAS_TEST), "not_sitting":~sitting, "all_except_copy":records != ALIAS_TEST}
    assert sum(groups[k].sum() for k in ("copy","other_sitting","not_sitting")) == len(test)
    results, arrays, distances = [], {}, []
    for method, seeds in (("ExtraTrees",range(1,6)), ("1NN",[0])):
        for seed in seeds:
            predictions = {}
            for condition, train in subsets.items():
                if method == "ExtraTrees":
                    estimator = ExtraTreesClassifier(n_estimators=128, criterion="entropy", max_features="sqrt",
                                      class_weight="balanced", bootstrap=False, random_state=seed, n_jobs=1)
                else:
                    estimator = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1,algorithm="kd_tree"))
                estimator.fit(x[train], y[train])
                pred = estimator.predict(x[test])
                predictions[condition] = pred
                arrays[f"{method}_{seed}_{condition}"] = pred.astype(np.int8)
                if method == "1NN":
                    scaled = estimator[0].transform(x[test][groups["copy"]])
                    dist = estimator[1].kneighbors(scaled)[0].ravel()
                    distances.append((condition, len(dist), int((dist == 0).sum()), np.median(dist)))
                for group, mask in groups.items():
                    actual, now = truth[mask], pred[mask]
                    before = predictions["all"][mask]
                    gains = np.count_nonzero((before != actual) & (now == actual))
                    losses = np.count_nonzero((before == actual) & (now != actual))
                    right = np.count_nonzero(now == actual)
                    assert right == np.count_nonzero(before == actual) + gains - losses
                    macro = (f1_score(actual, now, labels=np.arange(len(names)), average="macro",zero_division=0)
                             if group in ("all","all_except_copy") else np.nan)
                    results.append((method,seed,condition,group,len(train),len(actual),right,accuracy_score(actual,now),
                                    macro,np.count_nonzero(before != now),gains,losses))
    q = pd.DataFrame(results,columns=["model","seed","condition","test_group","train_windows","test_windows","correct",
                                      "accuracy","macro_f1","changed","wrong_to_correct","correct_to_wrong"])
    q.to_csv(HERE / "scores.csv",index=False,float_format="%.9f")
    mean = q.groupby(["model","condition","test_group"],sort=False)[
        ["test_windows","correct","accuracy","macro_f1","changed","wrong_to_correct","correct_to_wrong"]].mean()
    mean.to_csv(HERE / "mean_scores.csv",float_format="%.9f")
    k = pd.DataFrame(distances, columns=["condition","windows","exact_zero_distance","median_standardized_distance"])
    assert k.set_index("condition").loc["all","exact_zero_distance"] == 68
    k.to_csv(HERE / "copy_nn_distances.csv",index=False)
    np.savez_compressed(HERE / "predictions.npz",truth=truth,label_names=np.asarray(names,dtype=str),
                        copy=groups["copy"],sitting=sitting, **arrays)
    print(q[q.test_group.eq("all")].groupby(["model","condition"])[["correct","accuracy","macro_f1","changed"]].mean())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
