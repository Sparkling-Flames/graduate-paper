"""Frozen follow-up on the published MotionSense 3-NN using identical test rows."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from replay_knn import ARCHIVED_ACCURACY, HERE, load


def vote(neighbor_labels, classes):
    counts = np.column_stack([(neighbor_labels == label).sum(axis=1) for label in classes])
    return classes[np.argmax(counts, axis=1)]


def run(archive):
    x, y, trial, person = load(archive)
    train, test = trial < 10, trial > 10
    known = (person == 1) & (y == "sit")
    paired = known[test]
    n = int(paired.sum())
    assert n == int(known[train].sum()) == 10292
    eligible = train & (y == "sit") & ~known
    ids, lengths = np.unique(person[eligible], return_counts=True)
    choices = sorted((length, f"sit_5/sub_{p}.csv", p) for p, length in zip(ids, lengths) if length >= n)
    size, filename, alternate = choices[0]
    assert len(ids) == 23 and len(choices) == 9 and size == 10326
    control = np.flatnonzero(eligible & (person == alternate))[:n]
    fit = train.copy()
    fit[control] = False
    assert (fit & known).sum() == n and train.sum() - fit.sum() == n
    model = KNeighborsClassifier(n_neighbors=3).fit(x[train], y[train])
    original = model.predict(x[test])
    truth = y[test]
    assert np.mean(original == truth) == ARCHIVED_ACCURACY
    altered = KNeighborsClassifier(n_neighbors=3).fit(x[fit], y[fit]).predict(x[test])

    # Remove only the training row aligned to this particular test row.
    train_y = y[train]
    matched = np.flatnonzero(known[train])
    target = x[test][paired]
    assert np.array_equal(x[train][matched], target)
    distances, neighbors = model.kneighbors(target, n_neighbors=5)
    same_source_row = neighbors == matched[:, None]
    zero = distances == 0
    assert (zero == same_source_row).all() and (zero.sum(axis=1) == 1).all()
    before = vote(train_y[neighbors[:, :3]], model.classes_)
    assert np.array_equal(before, original[paired])
    first_four = neighbors[:, :4]
    after_labels = train_y[first_four[~same_source_row[:, :4]].reshape(n, 3)]
    after = vote(after_labels, model.classes_)
    keep_recording_out = train & ~known
    whole_out = KNeighborsClassifier(n_neighbors=3).fit(x[keep_recording_out], y[keep_recording_out]).predict(target)
    diagnostics = {"matched_control": filename, "control_raw_rows": size, "control_rows_removed": n,
                   "eligible_control_recordings": len(choices), "duplicate_test_rows": n,
                   "unique_aligned_zero_distance": int(zero[:, 0].sum()),
                   "tie_at_original_neighbor_cutoff": int((distances[:, 2] == distances[:, 3]).sum()),
                   "tie_at_removed_neighbor_cutoff": int((distances[:, 3] == distances[:, 4]).sum()),
                   "three_way_vote_ties_after_removal": int(((after_labels[:, 0] != after_labels[:, 1])
                       & (after_labels[:, 0] != after_labels[:, 2]) & (after_labels[:, 1] != after_labels[:, 2])).sum()),
                   "same_prediction_after_row_or_file_removal": int((whole_out == after).sum()),
                   "same_correctness_after_row_or_file_removal": int(((whole_out == truth[paired]) == (after == truth[paired])).sum())}
    pd.DataFrame([diagnostics]).to_csv(HERE / "neighbor_diagnostics.csv", index=False)
    without_twin = original.copy()
    without_twin[paired] = after
    subsets = {"all": np.ones(len(truth), bool), "known_copy": paired, "other_test_rows": ~paired}
    scores = []
    for name, pred in (("delete_equal_rows_other_recording", altered), ("leave_one_aligned_twin_out", without_twin)):
        for subset, keep in subsets.items():
            a = original[keep] == truth[keep]
            b = pred[keep] == truth[keep]
            scores.append((name, subset, keep.sum(), b.sum(), b.mean(), (b & ~a).sum(), (a & ~b).sum()))
    out = pd.DataFrame(scores, columns=["control", "test_subset", "test_rows", "correct_rows", "accuracy",
                                        "newly_correct_vs_original", "newly_wrong_vs_original"])
    out.to_csv(HERE / "knn_controls.csv", index=False)
    print(filename, "eligible", len(choices), "exact unique first neighbors", (zero[:, 0]).sum())
    print(out.to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
