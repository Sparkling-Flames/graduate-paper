"""Separate training-record audio and latitude origins with fixed test data and 119 features."""
from itertools import product
from pathlib import Path
import sys

from joblib import parallel_backend
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "review_20261202"
sys.path.insert(0, str(REVIEW))
from review import fit_predict, prepare, swap_sets


def latitude_differences(left, right):
    # Degree differences along the latitude axis only; never export location values.
    bounds = [0, 0.0001, 0.001, 0.01]
    intervals = pd.cut(np.abs(left - right), bins=[-np.inf, *bounds, np.inf],
                       labels=["zero", "(0,0.0001]", "(0.0001,0.001]", "(0.001,0.01]", ">0.01"])
    return intervals.value_counts().rename_axis("absolute_latitude_difference_degrees").rename("pairs")


def run(cache):
    with parallel_backend("threading"):
        meta, features = prepare(cache)
    test, plans = swap_sets(meta)
    y, labels = pd.factorize(meta.label, sort=True)
    shared = np.intersect1d(plans[0][0], plans[1][0])
    anchors = [meta.loc[np.setdiff1d(train, shared)].sort_values(["person", "label"])
               for train, _ in plans]
    keys = ["person", "label", "platform", "win"]
    pd.testing.assert_frame_equal(anchors[0][keys].reset_index(drop=True),
                                  anchors[1][keys].reset_index(drop=True))
    left, right = (part.index.to_numpy() for part in anchors)
    assert len(test) == 1288 and len(shared) == 942 and len(left) == len(right) == 322
    assert all(len(train) == 1264 for train, _ in plans)
    assert len(labels) == 15 and meta.person.iloc[test].nunique() == 56
    context = features["context"]
    assert context.shape == (2874, 53)
    assert (pd.DataFrame(context).groupby(meta.record).nunique() == 1).all().all()
    support = []
    for dtype in (np.float64, np.float32):
        for name, group in [("audio", slice(0, 52)), ("latitude", slice(52, 53))]:
            values = context[:, group].astype(dtype)
            different = (values[left] != values[right]).any(axis=1)
            support.append((dtype.__name__, name, len(left), different.sum()))
    people, person_index = np.unique(meta.person.iloc[test], return_inverse=True)
    weights = np.random.default_rng(2718).multinomial(
        len(people), np.full(len(people), 1 / len(people)), size=2000)
    truth = y[test]
    classes = np.arange(len(labels))

    def subject_counts(values, mask):
        idx = person_index[mask] * len(labels) + values[mask]
        return np.bincount(idx, minlength=len(people) * len(labels)).reshape(len(people), len(labels))

    included = np.ones(len(test), bool)
    class_counts = subject_counts(truth, included)
    curves, scores = {}, []
    for unit, swap_audio, swap_lat in product(["native", "common_g"], [False, True], [False, True]):
        original = features["full_" + unit]
        x = original.copy()
        for exchange, cols in [(swap_audio, slice(66, 118)), (swap_lat, slice(118, 119))]:
            if exchange:
                x[left, cols] = original[right, cols]
                x[right, cols] = original[left, cols]
        assert np.array_equal(x[test], original[test]) and np.array_equal(x[shared], original[shared])
        for seed in range(1, 21):
            joined = {same: np.full(len(test), -1) for same in (True, False)}
            for train, seen in plans:
                prediction = fit_predict(x, y, train, test, seed)
                joined[True][seen] = prediction[seen]
                joined[False][~seen] = prediction[~seen]
            for acc, prediction in joined.items():
                assert (prediction >= 0).all()
                cell = (acc, acc != swap_audio, acc != swap_lat)
                scores.append((*cell, unit, seed, f1_score(truth, prediction, labels=classes, average="macro")))
                true_pos = subject_counts(truth, truth == prediction)
                denominator = weights @ (class_counts + subject_counts(prediction, included))
                boot = np.divide(2 * (weights @ true_pos), denominator,
                                 out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
                key = (cell, unit)
                curves[key] = curves.get(key, 0) + boot.mean(axis=1) / 20

    cols = ["same_acc", "same_audio", "same_latitude"]
    frame = pd.DataFrame(scores, columns=[*cols, "unit", "seed", "macro_f1"])
    assert len(frame) == 320 and not frame.duplicated([*cols, "unit", "seed"]).any()
    old = pd.read_csv(REVIEW / "context_swap_scores.csv")
    check = frame[frame.same_audio == frame.same_latitude].merge(old, how="inner", validate="1:1",
            left_on=["seed", "unit", "same_acc", "same_audio"],
            right_on=["seed", "unit", "same_acc", "same_context"], suffixes=("", "_old"))
    assert len(check) == len(old) == 160
    np.testing.assert_allclose(check.macro_f1, check.macro_f1_old, rtol=0, atol=1e-10)

    pivot = frame.pivot(index=[*cols, "seed"], columns="unit", values="macro_f1")
    pivot["gain_pp"] = 100 * (pivot.common_g - pivot.native)
    cells = pivot.groupby(level=[0, 1, 2]).agg(
        native_macro_f1=("native", "mean"), common_g_macro_f1=("common_g", "mean"),
        gain_pp=("gain_pp", "mean"), positive_seeds=("gain_pp", lambda x: (x > 0).sum()))
    differences = {cell: 100 * (curves[cell, "common_g"] - curves[cell, "native"])
                   for cell in cells.index}
    contrasts = []
    for acc, fixed, varying in product([False, True], [False, True], ["audio", "latitude"]):
        low = (acc, False, fixed) if varying == "audio" else (acc, fixed, False)
        high = (acc, True, fixed) if varying == "audio" else (acc, fixed, True)
        delta = pivot.loc[high, "gain_pp"] - pivot.loc[low, "gain_pp"]
        lo, hi = np.quantile(differences[high] - differences[low], [.025, .975])
        contrasts.append((acc, varying, fixed, delta.mean(), lo, hi, (delta < 0).sum()))
    effects = pd.DataFrame(contrasts, columns=["same_acc", "block_changed_to_same", "other_block_same",
                                               "effect_pp", "subject_low_pp", "subject_high_pp", "negative_seeds"])
    pd.DataFrame(support, columns=["precision", "block", "total_pairs", "different_pairs"]).to_csv(
        HERE / "pair_support.csv", index=False)
    frame.to_csv(HERE / "scores.csv", index=False, float_format="%.12f")
    cells.to_csv(HERE / "cells.csv", float_format="%.8f")
    latitude_differences(context[left, 52], context[right, 52]).to_csv(HERE / "latitude_differences.csv")
    effects.to_csv(HERE / "contrasts.csv", index=False, float_format="%.8f")
    print("Prior 160 score entries reproduced, maximum difference",
          np.max(np.abs(check.macro_f1 - check.macro_f1_old)), flush=True)
    print(cells.to_string(), effects.to_string(index=False), support, sep="\n", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
