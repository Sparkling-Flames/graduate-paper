"""Replay the published WilliamLin630/MotionSense row-level activity KNN (cells 10, 58, 61–64)."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from audit import ARCHIVE_NAME, HERE

ARCHIVED_ACCURACY = 0.5768166580672804


def load(archive):
    features, labels, trials, participants = [], [], [], []
    with ZipFile(archive) as z:
        for filename in z.namelist():
            match = ARCHIVE_NAME.fullmatch(filename)
            if not match:
                continue
            activity, trial, person = match.groups()
            columns = ["Unnamed: 0"] + [f"{group}.{axis}" for group in ("rotationRate", "userAcceleration") for axis in "xyz"]
            frame = pd.read_csv(z.open(filename), usecols=columns)[columns]
            for group in ("rotationRate", "userAcceleration"):
                x, y, zaxis = (frame[f"{group}.{axis}"] for axis in "xyz")
                frame[group + "_norm"] = np.sqrt(x**2 + y**2 + zaxis**2)
            features.append(frame.to_numpy())
            labels.append(np.full(len(frame), activity))
            trials.append(np.full(len(frame), int(trial), dtype=np.int8))
            participants.append(np.full(len(frame), int(person), dtype=np.int8))
    return tuple(np.concatenate(part) for part in (features, labels, trials, participants))


def run(archive):
    x, y, trial, person = load(archive)
    known = (person == 1) & (y == "sit") & np.isin(trial, [5, 13])
    train, test = trial <= 9, trial > 10
    assert x.shape == (1412865, 9) and train.sum() == 1081446 and test.sum() == 331419
    assert (known & train).sum() == (known & test).sum() == 10292
    assert np.array_equal(x[known & train], x[known & test])
    subsets = {"all": np.ones(test.sum(), bool), "known_copy": known[test], "other_test_rows": ~known[test]}
    original = None
    rows, change = [], []
    truth = y[test]
    for label, fit in (("as_published", train), ("without_known_training_copy", train & ~known)):
        model = KNeighborsClassifier(n_neighbors=3).fit(x[fit], y[fit])
        pred = model.predict(x[test])
        if original is None:
            original = pred
        for subset, keep in subsets.items():
            correct = pred[keep] == truth[keep]
            old_correct = original[keep] == truth[keep]
            rows.append((label, subset, fit.sum(), keep.sum(), correct.sum(), correct.mean(),
                         (correct & ~old_correct).sum(), (~correct & old_correct).sum()))
        change.append(abs(np.mean(pred == truth) - ARCHIVED_ACCURACY))
    result = pd.DataFrame(rows, columns=["training", "test_subset", "training_rows", "test_rows", "correct_rows",
                                        "accuracy", "newly_correct_vs_original", "newly_wrong_vs_original"])
    result.to_csv(HERE / "knn_replay.csv", index=False)
    print(result.to_string(index=False), flush=True)
    print("Absolute difference from notebook's original KNN accuracy:", change[0], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
