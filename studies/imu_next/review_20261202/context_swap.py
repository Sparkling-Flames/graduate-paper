"""Paired diagnostic separating the recording origin of acceleration and context."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from review import HERE, fit_predict, prepare, swap_sets


def run(cache):
    meta, features = prepare(cache)
    y, labels = pd.factorize(meta.label, sort=True)
    test, plans = swap_sets(meta)
    assert len(test) == 1288 and len(labels) == 15
    left, right = (plan[0] for plan in plans)
    shared = np.intersect1d(left, right)
    anchors = []
    for train in (left, right):
        ordered = meta.loc[np.setdiff1d(train, shared)].sort_values(["person", "label"])
        anchors.append(ordered.index.to_numpy())
    keys = ["person", "label", "platform", "win"]
    assert len(anchors[0]) == 322 and len(shared) == 942
    pd.testing.assert_frame_equal(meta.loc[anchors[0], keys].reset_index(drop=True),
                                  meta.loc[anchors[1], keys].reset_index(drop=True))
    people, person_index = np.unique(meta.person.iloc[test], return_inverse=True)
    weights = np.random.default_rng(2718).multinomial(
        len(people), np.repeat(1 / len(people), len(people)), size=2000)
    curves = {}
    scores = []
    for mode in ("native", "common_g"):
        for exchange in (False, True):
            x = features["full_" + mode].copy()
            if exchange:
                for src, dst in (anchors, anchors[::-1]):
                    x[dst, 66:] = features["context"][src]
            for seed in range(1, 21):
                combined = np.empty((2, len(test)), int)
                for train, seen in plans:
                    pred = fit_predict(x, y, train, test, seed)
                    combined[0, seen] = pred[seen]
                    combined[1, ~seen] = pred[~seen]
                for i, pred in enumerate(combined):
                    key = (mode, i == 0, (i == 0) != exchange)
                    truth = y[test]
                    bins = len(people) * len(labels)
                    def counts(values, mask):
                        cells = person_index[mask] * len(labels) + values[mask]
                        return np.bincount(cells, minlength=bins).reshape(len(people), len(labels))
                    all_rows = np.ones(len(test), dtype=bool)
                    tp = weights @ counts(truth, truth == pred)
                    denom = weights @ (counts(truth, all_rows) + counts(pred, all_rows))
                    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
                    curves[key] = curves.get(key, 0) + f1.mean(axis=1) / 20
                    scores.append((mode, seed, i == 0, (i == 0) != exchange,
                                   f1_score(y[test], pred, average="macro", labels=np.arange(len(labels)))))
    frame = pd.DataFrame(scores, columns=["unit", "seed", "same_acc", "same_context", "macro_f1"])
    archived = pd.read_csv(HERE / "paired_scores.csv")
    for row in frame[frame.same_acc == frame.same_context].itertuples():
        split = "sibling" if row.same_acc else "other_record"
        ref = archived.query("seed == @row.seed and split == @split and method == @method",
                             local_dict={"row": row, "split": split, "method": "full_" + row.unit})
        np.testing.assert_allclose(row.macro_f1, ref.macro_f1.item(), atol=1e-8)
    frame.to_csv(HERE / "context_swap_scores.csv", index=False)
    effects = {(a, c): curves["common_g", a, c] - curves["native", a, c]
               for a in (False, True) for c in (False, True)}
    intervals = [(a, *np.percentile(100 * (effects[a, True] - effects[a, False]), [2.5, 97.5]))
                 for a in (False, True)]
    pd.DataFrame(intervals, columns=["same_acc", "context_effect_low_pp", "context_effect_high_pp"]).to_csv(
        HERE / "context_swap_intervals.csv", index=False)
    print(frame.groupby(["same_acc", "same_context", "unit"]).macro_f1.mean())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
