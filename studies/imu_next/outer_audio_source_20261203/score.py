"""Route archived outer predictions using each source cell's inner validation choice."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "outer_record_choice_20261203"
sys.path.insert(0, str(HERE.parent))
from audio_windows_20261202.run import bootstrap_curve

CELLS = ("same_same", "same_other", "other_same", "other_other")
MODES = ("native", "common_g", "rms")
SEEDS = tuple(range(1, 21))
FOLDS = range(3)
CLASSES = 15
TOL = 1e-10


def macro_pct(truth, prediction):
    """Equal weight for all 15 classes, including zero if a denominator is zero."""
    correct = np.bincount(truth[truth == prediction], minlength=CLASSES)
    denominator = (np.bincount(truth, minlength=CLASSES)
                   + np.bincount(prediction, minlength=CLASSES))
    return 100 * np.divide(2 * correct, denominator, where=denominator > 0,
                           out=np.zeros(CLASSES, float)).mean()


def verify_indices(inner_truth, outer_truth, people, records):
    outer = pd.read_csv(ORIGINAL / "test_index.csv")
    for field, values in (("class_id", outer_truth), ("person", people), ("record", records)):
        np.testing.assert_array_equal(outer[field], values)
    assert outer.shape[0] == 2493 and outer.person.nunique() == 50
    assert outer.record.nunique() == 831 and sorted(outer.outer_fold.unique()) == list(FOLDS)
    assert not outer.duplicated(["record", "window"]).any()
    assert (outer.groupby("record")[["class_id", "person", "outer_fold"]].nunique() == 1).all().all()
    assert (outer.groupby("record").size() == 3).all() and set(outer.window) == {0, 1, 2}

    inner = pd.read_csv(HERE / "inner_index.csv").sort_values(["fold", "position"])
    assert len(inner) == inner_truth.size and sorted(inner.fold.unique()) == list(FOLDS)
    keys = ["record", "window", "person", "class_id"]
    for fold in FOLDS:
        rows = inner.loc[inner.fold == fold]
        np.testing.assert_array_equal(rows.position, np.arange(1108))
        np.testing.assert_array_equal(rows.class_id, inner_truth[fold])
        matched = rows.merge(outer, on=keys, validate="one_to_one")
        assert len(matched) == len(rows) and (matched.outer_fold != fold).all()
        assert set(matched.record) == set(outer.loc[outer.outer_fold != fold, "record"])
        assert (matched.groupby("record").size() == 2).all()
    assert (inner.groupby(keys).size() == 2).all()
    return outer.outer_fold.to_numpy()


def run():
    with np.load(HERE / "inner_predictions.npz") as data:
        for field, expected in (("cells", CELLS), ("modes", MODES), ("seeds", SEEDS)):
            np.testing.assert_array_equal(data[field], expected)
        inner, inner_truth = data["predictions"], data["truth"]
    with np.load(ORIGINAL / "outer_predictions.npz") as data:
        old_predictions, truth = data["predictions"], data["truth"]
        people, records = data["person"], data["record"]
        assert len(data["label_names"]) == CLASSES
    assert inner.shape == (3, 4, 3, 20, 1108) and inner_truth.shape == (3, 1108)
    assert old_predictions.shape == (5, 20, 2493)
    for labels in (inner, inner_truth, old_predictions, truth):
        assert np.issubdtype(labels.dtype, np.integer) and labels.min() >= 0 and labels.max() < CLASSES
    fold_of = verify_indices(inner_truth, truth, people, records)
    np.testing.assert_array_equal(np.bincount(fold_of), [831] * 3)
    np.testing.assert_array_equal(np.unique(people), np.arange(50))
    old_scores = pd.read_csv(ORIGINAL / "scores.csv").set_index(["fold", "mode", "seed"])
    assert len(old_scores) == 180 and old_scores.index.is_unique
    original_choices = pd.read_csv(ORIGINAL / "choices.csv").set_index(["fold", "validation"])
    original_pooled = pd.read_csv(ORIGINAL / "pooled.csv").set_index("policy")
    original_effects = pd.read_csv(ORIGINAL / "effects.csv").set_index(["policy", "comparison"])

    seed_rows, choice_rows = [], []
    diagonal_errors, outer_errors = [], []
    routed = {mode: arr for mode, arr in zip(MODES, old_predictions[:3])}
    routed.update({cell: np.full_like(old_predictions[0], -1) for cell in CELLS})
    for fold in FOLDS:
        mask = fold_of == fold
        np.testing.assert_array_equal(np.unique(truth[mask]), np.arange(CLASSES))
        for m, mode in enumerate(MODES):
            for s, seed in enumerate(SEEDS):
                result = macro_pct(truth[mask], old_predictions[m, s, mask])
                original = old_scores.at[(fold, mode, seed), "outer_pct"]
                outer_errors.append(abs(result - original))
        for c, cell in enumerate(CELLS):
            means = []
            for m, mode in enumerate(MODES):
                scores = [macro_pct(inner_truth[fold], p) for p in inner[fold, c, m]]
                for seed, score in zip(SEEDS, scores):
                    seed_rows.append((fold, cell, mode, seed, score))
                    if cell in ("same_same", "other_other"):
                        side = cell.split("_")[0]
                        original = old_scores.at[(fold, mode, seed), f"inner_{side}_pct"]
                        diagonal_errors.append(abs(score - original))
                means.append(np.mean(scores))
            winner = int(np.argmax(means))  # First in MODES wins an exact tie.
            if cell in ("same_same", "other_other"):
                assert MODES[winner] == original_choices.at[(fold, cell.split("_")[0]), "choice"]
            ordered = np.argsort(-np.asarray(means), kind="stable")
            runner_up = int(ordered[1])
            choice_rows.append((fold, cell, MODES[winner], *means, MODES[runner_up],
                                means[winner] - means[runner_up]))
            routed[cell][:, mask] = old_predictions[winner][:, mask]
    assert len(diagonal_errors) == 360 and max(diagonal_errors) < TOL
    assert len(outer_errors) == 180 and max(outer_errors) < TOL
    np.testing.assert_array_equal(routed["same_same"], old_predictions[3])
    np.testing.assert_array_equal(routed["other_other"], old_predictions[4])
    choices = pd.DataFrame(choice_rows, columns=["fold", "cell", "choice", *[m + "_pct" for m in MODES],
                                                 "runner_up", "margin_pp"])
    by_fold = choices.pivot(index="fold", columns="cell", values="choice")

    # Paired participant draws are shared by every policy and each of the 20 model seeds.
    weights = np.random.default_rng(2718).multinomial(50, np.full(50, 1 / 50), size=2000)
    pooled, curves, correct = {}, {}, {}
    for name, arr in routed.items():
        assert arr.min() >= 0
        pooled[name] = np.mean([macro_pct(truth, p) for p in arr])
        curves[name] = 100 * np.mean([bootstrap_curve(truth, p, people, weights, CLASSES)
                                      for p in arr], axis=0)
        correct[name] = (arr == truth).sum(axis=1).mean()
    old_names = {**{m: m for m in MODES}, "same_same": "select_same", "other_other": "select_other"}
    for name, old_name in old_names.items():
        np.testing.assert_allclose(pooled[name], original_pooled.at[old_name, "outer_macro_f1_pct"],
                                   rtol=0, atol=TOL)

    contrasts = []
    old_effects_checked = set()
    pairs = [(right, left) for left, right in combinations(CELLS, 2)]
    pairs += [(cell, mode) for cell in CELLS for mode in MODES]
    for first, second in pairs:
        low, high = np.percentile(curves[first] - curves[second], [2.5, 97.5])
        delta = pooled[first] - pooled[second]
        if first in old_names and second in old_names:
            key = (old_names[first], old_names[second])
            if key in original_effects.index:
                np.testing.assert_allclose([delta, low, high], original_effects.loc[
                    key, ["delta_pp", "low_pp", "high_pp"]], rtol=0, atol=TOL)
                old_effects_checked.add(key)
        reference = by_fold[second] if second in CELLS else second
        changed_folds = by_fold.index[by_fold[first] != reference].tolist()
        mismatch = (routed[first] != routed[second]).sum(axis=1)
        contrasts.append((first, second, delta, low, high, len(changed_folds),
                          ",".join(map(str, changed_folds)), bool(np.all(mismatch == 0)),
                          mismatch.mean(), correct[first] - correct[second]))

    assert old_effects_checked == set(original_effects.index)
    pd.DataFrame(seed_rows, columns=["fold", "cell", "mode", "seed", "inner_macro_f1_pct"]).to_csv(
        HERE / "inner_scores.csv", index=False)
    choices.to_csv(HERE / "choices.csv", index=False)
    policy_rows = []
    for name in (*CELLS, *MODES):
        fold_choices = [by_fold.at[f, name] if name in CELLS else name for f in FOLDS]
        fold_scores = [np.mean([macro_pct(truth[fold_of == f], p[fold_of == f]) for p in routed[name]])
                       for f in FOLDS]
        policy_rows.append((name, pooled[name], correct[name], *fold_choices, *fold_scores))
    pd.DataFrame(policy_rows, columns=["policy", "outer_macro_f1_pct", "mean_correct_windows",
                                       "fold0", "fold1", "fold2", "fold0_outer_pct", "fold1_outer_pct",
                                       "fold2_outer_pct"]).to_csv(HERE / "outer_policy.csv", index=False)
    pd.DataFrame(contrasts, columns=["policy", "comparison", "delta_pp", "low_pp", "high_pp",
                                     "changed_choice_count", "changed_folds", "predictions_identical",
                                     "mean_changed_predictions", "mean_net_correct_windows"]).to_csv(
        HERE / "contrasts.csv", index=False)
    verification = {
        "inner_seed_scores": len(seed_rows), "old_diagonal_inner_scores_checked": len(diagonal_errors),
        "max_diagonal_inner_error_pp": max(diagonal_errors), "old_outer_fold_scores_checked": len(outer_errors),
        "max_outer_fold_error_pp": max(outer_errors), "old_diagonal_choices_matched": 6,
        "old_selected_prediction_entries_matched": 2 * old_predictions[0].size,
        "old_pooled_scores_matched": len(old_names), "old_paired_effect_intervals_matched": len(old_effects_checked),
        "inner_index_rows_matched": inner_truth.size, "outer_index_rows_matched": len(truth),
        "outer_participants": len(np.unique(people)), "outer_records": len(np.unique(records)),
        "outer_windows_by_fold": np.bincount(fold_of).tolist(), "class_count": CLASSES,
        "model_seeds": list(SEEDS), "paired_bootstrap_replicates": len(weights), "bootstrap_seed": 2718,
        "bootstrap_unit": "participant", "bootstrap_conditions_on": "fixed fitted models and fold choices",
    }
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
