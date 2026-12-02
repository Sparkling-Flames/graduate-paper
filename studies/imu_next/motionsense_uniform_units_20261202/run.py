"""Test uniform g versus SI on a source-verified row-level MotionSense 3-NN."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "motionsense_split_audit_20261202"))
from replay_knn import load

ACCEL_COLS = [4,5,6,8]
G = 9.80665


def main(archive):
    x, labels, trial, person = load(archive)
    y, names = pd.factorize(labels, sort=True)
    assert x.shape == (1412865,9) and len(names) == 6
    # The two magnitude columns follow the six axis columns in the archived notebook.
    np.testing.assert_allclose(x[::2003,7], np.linalg.norm(x[::2003,1:4],axis=1))
    np.testing.assert_allclose(x[::2003,8], np.linalg.norm(x[::2003,4:7],axis=1))
    train, test = trial <= 9, trial > 10
    known = (person == 1) & (labels == "sit") & np.isin(trial,[5,13])
    t = np.flatnonzero(test)
    truth, copy = y[t], known[t]
    np.testing.assert_array_equal(x[known & train], x[known & test])
    assert (train.sum(), len(t), (train & known).sum(), copy.sum()) == (1081446,331419,10292,10292)
    si = x.copy()
    si[:,ACCEL_COLS] *= G
    index = np.linspace(0,len(t)-1,4096,dtype=int)
    assert len(np.unique(index)) == 4096
    groups = {"all":np.ones(len(t),bool), "known_copy":copy, "other":~copy}
    archived = pd.read_csv(HERE.parent / "motionsense_split_audit_20261202" / "knn_replay.csv")
    reference = archived.set_index(["training","test_subset"]).correct_rows
    pred = {}
    outputs, matches = [], []
    for selection,fit in (("full",train), ("dedup", train & ~known)):
        geometry = {}
        for unit, features in (("g",x), ("si",si)):
            model = KNeighborsClassifier(n_neighbors=3).fit(features[fit], y[fit])
            curr = model.predict(features[t])
            pred[selection + "_" + unit] = curr.astype(np.int8)
            if unit == "g":
                dist, rank = model.kneighbors(features[t[index]])
                geometry = {"dist":dist, "rank":rank, "pred":curr[index]}
            for name,mask in groups.items():
                old = pred[selection + "_g"][mask]
                actual, now = truth[mask], curr[mask]
                correct = np.count_nonzero(actual == now)
                if unit == "g":
                    src = {"full":"as_published","dedup":"without_known_training_copy"}[selection]
                    grp = {"all":"all","known_copy":"known_copy","other":"other_test_rows"}[name]
                    assert correct == reference.loc[src,grp]
                macro = f1_score(actual, now, labels=range(6), average="macro") if name != "known_copy" else np.nan
                outputs.append((selection,unit,name,int(fit.sum()),int(mask.sum()),correct,correct/mask.sum(),macro,
                                np.count_nonzero(now != old),np.count_nonzero((now == actual) & (old != actual)),
                                np.count_nonzero((now != actual) & (old == actual))))
            print(selection,unit,"correct",int((curr==truth).sum()),flush=True)
        transformed = si[fit].copy()
        transformed[:,ACCEL_COLS] /= G
        retained = si[t[index]].copy()
        retained[:,ACCEL_COLS] /= G
        corrected = KNeighborsClassifier(n_neighbors=3).fit(transformed,y[fit])
        dist,rank = corrected.kneighbors(retained)
        matches.append((selection,len(index),int((corrected.predict(retained)==geometry["pred"]).sum()),
                        int(np.all(rank==geometry["rank"],axis=1).sum()),np.max(np.abs(dist-geometry["dist"]))))
    np.savez_compressed(HERE / "predictions.npz",truth=truth.astype(np.int8),copy=copy,person=person[t],
                        labels=np.asarray(names,dtype=str),**pred)
    pd.DataFrame(outputs,columns=["training","unit","test_subset","training_rows","test_rows","correct","accuracy",
                                "macro_f1","changed_vs_g","wrong_to_correct_vs_g","correct_to_wrong_vs_g"]).to_csv(
        HERE / "scores.csv",index=False,float_format="%.9f")
    pd.DataFrame(matches,columns=["training","tested_rows","same_prediction","same_three_neighbour_indices",
                                 "max_abs_distance_difference"]).to_csv(HERE / "geometry_check.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
