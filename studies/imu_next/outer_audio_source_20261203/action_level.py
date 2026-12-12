"""Score the existing 15-label predictions at the pre-specified six-action level."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "outer_record_choice_20261203"
LABEL_MAP = HERE.parents[1] / "journal_confirmation_20261203/fixed_context/results/label_mapping.csv"


def macro_f1(truth, seeds, n_classes):
    """Fixed-label macro F1 for each seed first, then average over seeds."""
    scores = []
    base = n_classes * np.asarray(truth, dtype=int)
    for pred in seeds:
        counts = np.bincount(base + pred, minlength=n_classes**2).reshape(n_classes, n_classes)
        den = counts.sum(0) + counts.sum(1)
        f1 = np.divide(2 * counts.diagonal(), den, out=np.zeros(n_classes), where=den > 0)
        scores.append(100 * f1.mean())
    return float(np.mean(scores))


def main():
    mapping = pd.read_csv(LABEL_MAP).sort_values("class_id")
    six = mapping.base_class_id.to_numpy()
    np.testing.assert_array_equal(mapping.class_id, np.arange(15))
    np.testing.assert_array_equal(np.unique(six), np.arange(6))
    with np.load(HERE / "inner_predictions.npz") as inner:
        truth = inner["truth"]
        preds = inner["predictions"]
        cells = inner["cells"].astype(str).tolist()
        modes = inner["modes"].astype(str).tolist()
        np.testing.assert_array_equal(inner["seeds"], np.arange(1, 21))
    with np.load(ORIGINAL / "outer_predictions.npz") as outer:
        np.testing.assert_array_equal(outer["label_names"], mapping.label.to_numpy())
        outer_truth = outer["truth"]
        outer_preds = outer["predictions"][:3]
    index = pd.read_csv(ORIGINAL / "test_index.csv")
    np.testing.assert_array_equal(index.class_id, outer_truth)
    folds = index.outer_fold.to_numpy()
    assert modes == ["native", "common_g", "rms"] and preds.shape == (3, 4, 3, 20, 1108)
    assert np.all((preds >= 0) & (preds < 15))
    assert np.all((truth >= 0) & (truth < 15))

    def score_selected(picks):
        routed = np.empty_like(outer_preds[0])
        for fold, pick in enumerate(picks):
            take = folds == fold
            routed[:, take] = outer_preds[pick][:, take]
        return macro_f1(six[outer_truth], six[routed], 6)

    rows, strategies = [], []
    for labels in (np.arange(15), six):
        count = len(np.unique(labels))
        for cell, name in enumerate(cells):
            picks = []
            for fold in range(3):
                scores = [macro_f1(labels[truth[fold]], labels[pred], count)
                          for pred in preds[fold, cell]]
                pick = int(np.argmax(scores))
                picks.append(pick)
                rows.append((count, name, fold, *scores, modes[pick]))
            strategies.append((count, name, *[modes[i] for i in picks], score_selected(picks)))

    fixed = modes.index("common_g")
    strategies.append((0, "fixed_g", *(["common_g"] * 3), score_selected([fixed] * 3)))
    scores_table = pd.DataFrame(rows, columns=["selection_classes", "cell", "fold", *modes, "choice"])
    primary = scores_table[scores_table.selection_classes == 15]
    old = pd.read_csv(ORIGINAL / "choices.csv")
    old["cell"] = old.validation.map({"same": "same_same", "other": "other_other"})
    check = old.merge(primary, on=["fold", "cell"], validate="one_to_one", suffixes=("_old", "_new"))
    assert len(check) == 6 and (check.choice_old == check.choice_new).all()
    scores_table.to_csv(HERE / "action_level_inner.csv", index=False)
    result = pd.DataFrame(strategies, columns=["selection_classes", "cell", "fold0", "fold1",
                                               "fold2", "outer_six_class_macro_f1_pct"])
    result.to_csv(HERE / "action_level_outer.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
