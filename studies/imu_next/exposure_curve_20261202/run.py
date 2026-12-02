"""Retrain on real windows while varying the fraction of target recordings exposed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_20261202"))
from review import HERE as ORIGINAL, fit_predict, prepare, swap_sets


def run(cache):
    with parallel_backend("threading"):
        meta, features = prepare(cache)
    targets, plans = swap_sets(meta)
    common = np.intersect1d(plans[0][0], plans[1][0])
    anchors = []
    for train, _ in plans:
        rows = meta.loc[np.setdiff1d(train, common)].sort_values(["person", "label"])
        anchors.append(rows.index.to_numpy())
    n = len(anchors[0])
    y, labels = pd.factorize(meta.label, sort=True)
    keys = ["person", "platform", "label", "win"]
    pd.testing.assert_frame_equal(*(meta.loc[rows, keys].reset_index(drop=True) for rows in anchors))
    assert (n, len(common), len(targets), len(labels)) == (322, 942, 1288, 15)
    archived = pd.read_csv(ORIGINAL / "paired_scores.csv").set_index(["split", "method", "seed"])
    scores = []
    for pair_seed in range(3100, 3105):
        order = np.random.default_rng(pair_seed).permutation(n)
        for level in (0, .25, .5, .75, 1):
            if level in (0, 1) and pair_seed != 3100:
                continue
            k = int(np.floor(level * n + .5))
            exposed = np.zeros(n, dtype=bool)
            exposed[order[:k]] = True
            train_test = []
            for side, (_, target_on_side) in enumerate(plans):
                rows = np.where(exposed, anchors[side], anchors[1-side])
                train = np.sort(np.r_[common, rows])
                test = targets[target_on_side]
                assert len(train) == 1264 and set(train).isdisjoint(test)
                assert meta.record.iloc[test].isin(meta.record.iloc[train]).sum() == 2*k
                train_test.append((train, test))
            test_truth = np.concatenate([y[test] for _, test in train_test])
            for seed in range(1, 21):
                for unit in ("native", "common_g"):
                    x = features["full_" + unit]
                    pred = np.concatenate([fit_predict(x, y, train, test, seed) for train, test in train_test])
                    score = f1_score(test_truth, pred, average="macro", labels=np.arange(len(labels)))
                    if level in (0, 1):
                        split = "sibling" if level == 1 else "other_record"
                        np.testing.assert_allclose(score, archived.at[(split, "full_" + unit, seed), "macro_f1"],
                                                   rtol=0, atol=1e-8)
                    scores.append((level, k, 4*k, pair_seed, seed, unit, score))
    table = pd.DataFrame(scores, columns=["nominal_fraction", "pairs_exposed", "test_windows_exposed",
                                          "pair_seed", "tree_seed", "unit", "macro_f1"])
    table.to_csv(HERE / "scores.csv", index=False)
    wide = table.pivot(index=["pairs_exposed", "pair_seed", "tree_seed"], columns="unit", values="macro_f1")
    wide = wide * 100
    wide["gain_pp"] = wide.common_g - wide.native
    per_order = wide.groupby(["pairs_exposed", "pair_seed"]).mean().reset_index()
    summary = wide.groupby("pairs_exposed").mean().join(per_order.groupby("pairs_exposed").gain_pp.agg(
        order_min_pp="min", order_max_pp="max"))
    summary.to_csv(HERE / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
