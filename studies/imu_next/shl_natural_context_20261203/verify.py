"""Recalculate reported cells, selections and substitution effects from saved predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
MODES = ("published", "converted", "rms")
SIDES = ("seen", "unseen")


def load(cohort, name):
    with np.load(cohort / (name + ".npz")) as saved:
        return saved["truth"], saved["predictions"]


def f1(truth, predictions):
    return 100 * f1_score(truth, predictions, labels=np.unique(truth), average="macro", zero_division=0)


def verify(cohort):
    y, predictions = load(cohort, "paired_predictions")
    scores = pd.read_csv(cohort / "scores.csv").set_index(["wifi", "representation", "exposure", "seed"])
    assert len(scores) == 240 and scores.index.is_unique
    for w, m, side, k in np.ndindex(predictions.shape[:-1]):
        np.testing.assert_allclose(f1(y, predictions[w, m, side, k]), scores.at[(w, MODES[m], SIDES[side], k + 1), "f1_pct"], atol=1e-9, rtol=0)
    pairs = pd.read_csv(cohort / "test_support.csv")
    np.testing.assert_array_equal(y, pairs.label)
    assert (pairs.groupby("pair").size() == 2).all()
    assert (pairs.groupby("pair")[["label", "session"]].nunique() == 1).all().all()
    if cohort.name == "hips":
        np.testing.assert_array_equal(predictions[:, 0], predictions[:, 1])
    exposure = pd.read_csv(cohort / "exposure.csv").groupby("condition").sum()
    assert exposure.at["seen", "true_shared_updates"] == len(y)
    assert exposure.at["unseen", "true_shared_updates"] == 0

    outer_y, outer = load(cohort, "outer_predictions")
    outer_rows = pd.read_csv(cohort / "outer_index.csv")
    np.testing.assert_array_equal(outer_y, outer_rows.label)
    choices = pd.read_csv(cohort / "choices.csv")
    for row in choices.itertuples():
        assert row.choice == MODES[np.argmax([getattr(row, mode) for mode in MODES])]
        fold = outer_rows.fold.eq(row.fold).to_numpy()
        selected = 3 + SIDES.index(row.exposure)
        np.testing.assert_array_equal(outer[row.wifi, selected][:, fold], outer[row.wifi, MODES.index(row.choice)][:, fold])
    outer_scores = pd.read_csv(cohort / "outer_scores.csv").set_index(["wifi", "policy"])
    for w, m in np.ndindex(outer.shape[:2]):
        policy = (*MODES, "select_seen", "select_unseen")[m]
        value = np.mean([f1(outer_y, seed) for seed in outer[w, m]])
        np.testing.assert_allclose(value, outer_scores.at[(w, policy), "f1_pct"], atol=1e-9, rtol=0)

    print(cohort.name, "paired / outer seconds:", len(y), len(outer_y))
    verify_matches(cohort)
    verify_matches(cohort / "wifi_six")
    parent_support = pd.read_csv(cohort / "matched_support.csv")
    full_support = pd.read_csv(cohort / "wifi_six" / "matched_support.csv")
    pd.testing.assert_frame_equal(parent_support[["session","label","same_is_earlier"]],
                                  full_support[["session","label","same_is_earlier"]])
    np.testing.assert_array_equal(load(cohort, "matched_predictions")[1][0],
                                  load(cohort / "wifi_six", "matched_predictions")[1][0])


def verify_matches(cohort):
    y_match, base = load(cohort, "matched_predictions")
    y_alt, alt = load(cohort, "fixed_substitution")
    support = pd.read_csv(cohort / "matched_support.csv")
    np.testing.assert_array_equal(y_match, y_alt)
    np.testing.assert_array_equal(y_match, support.label)
    same_value = support.different_update_same_value.to_numpy()
    np.testing.assert_array_equal(base[..., same_value], alt[..., same_value])
    np.testing.assert_array_equal(base[0], alt[0])
    cells = pd.read_csv(cohort / "matched_cells.csv").set_index(["wifi", "exposure"])
    substitutions = pd.read_csv(cohort / "fixed_substitution.csv").set_index(["mode", "exposure"])
    for w, m, side in np.ndindex(base.shape[:3]):
        original = np.mean([f1(y_match, seed) for seed in base[w, m, side]])
        np.testing.assert_allclose(original, cells.at[(w, SIDES[side]), MODES[m]], atol=1e-9, rtol=0)
        if w:
            row = substitutions.loc[(MODES[m], SIDES[side])]
            change = base[w, m, side] != alt[w, m, side]
            assert (row.targets, row.different_values) == (len(y_match), (~same_value).sum())
            assert (row.changed_predictions_all_seeds, row.affected_unique_targets) == (change.sum(), change.any(axis=0).sum())
            altered = np.mean([f1(y_match, seed) for seed in alt[w, m, side]])
            np.testing.assert_allclose([original, altered], [row.original_f1, row.substituted_f1], atol=1e-9, rtol=0)
    print(cohort.relative_to(HERE), "equidistant seconds:", len(y_match),
          "targets changing any prediction after substitution:", np.any(base != alt, axis=(0, 1, 2, 3)).sum())


if __name__ == "__main__":
    for cohort_name in ("hips", "radio"):
        verify(HERE / cohort_name)
