"""Score saved predictions using paired participants, seeds and acoustic contrasts."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CONTRASTS = [
    ("foreign_near", "foreign_far"), ("foreign_near", "foreign_middle"),
    ("foreign_middle", "foreign_far"), ("shift_0", "foreign_near"),
    ("shift_0", "shift_1"), ("shift_1", "shift_85"), ("shift_0", "shift_85"),
    ("same_matched", "foreign_matched"),
]


def f1_curve(truth, predictions, people, weights, classes):
    shape = (len(np.unique(people)), classes, len(predictions))
    tp, den = np.zeros(shape), np.zeros(shape)
    for k, prediction in enumerate(predictions):
        valid = prediction >= 0
        actual, predicted, base = truth[valid], prediction[valid], classes * people[valid]
        correct = actual == predicted
        def count(keys):
            return np.bincount(keys, minlength=shape[0] * classes).reshape(shape[:2])
        tp[:, :, k] = count(base[correct] + actual[correct])
        den[:, :, k] = count(base + actual) + count(base + predicted)
    num = weights @ tp.reshape(shape[0], -1)
    bottom = weights @ den.reshape(shape[0], -1)
    return 200 * np.divide(num, bottom, out=np.zeros_like(num), where=bottom > 0).mean(axis=1)


def acoustic_support(source):
    rows = []
    for name, group in source.groupby("condition", sort=False):
        used = group.loc[group.donor_record >= 0]
        distances = used.distance.quantile([.1, .5, .9])
        rows.append((name, len(used), used.record.nunique(), used.person.nunique(), used.class_id.nunique(),
                     used.shared_frames.min(), used.shared_frames.max(), used.exact_in_train.sum(), *distances))
    return pd.DataFrame(rows, columns=["condition", "record_rotations", "records", "people", "classes",
                        "min_shared_frames", "max_shared_frames", "exact_in_train", "distance_p10",
                        "distance_median", "distance_p90"]).set_index("condition")


def grouped_rates(truth, predictions, by):
    # Repeated seeds and rotations contribute to each person's or true class's rate.
    gap_hits = ((predictions[0] == truth).sum(axis=(0, 1))
                - (predictions[1] == truth).sum(axis=(0, 1)))
    n = (predictions[0] >= 0).sum(axis=(0, 1))
    num, den = np.bincount(by, weights=gap_hits), np.bincount(by, weights=n)
    return 100 * np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def summarize():
    source = pd.read_csv(HERE / "audio_pairs.csv")
    support = acoustic_support(source)
    with np.load(HERE / "predictions.npz") as archive:
        pred, truth, people = (archive[k] for k in ("predictions", "truth", "person"))
        models, conditions, labels = (archive[k].tolist() for k in ("models", "conditions", "labels"))
        records = archive["record"]
        np.testing.assert_array_equal(archive["units"], ["native", "common_g"])
    n = len(np.unique(people))
    weights = np.vstack([np.ones(n), np.random.default_rng(2718).multinomial(n, np.full(n, 1 / n), 2000)])
    idx = source.set_index(["rotation", "condition", "record"]).sort_index()
    distances = source.pivot(index=["rotation", "record"], columns="condition", values="distance")
    assert (distances.foreign_near <= distances.foreign_middle).all()
    assert (distances.foreign_middle <= distances.foreign_far).all()
    matched = distances[["same_matched", "foreign_matched"]].dropna()
    assert (matched.max(axis=1) <= 1.100001 * matched.min(axis=1)).all()
    for r, condition in np.ndindex(3, len(conditions)):
        valid = idx.loc[(r, conditions[condition])].loc[records, "donor_record"].to_numpy() >= 0
        assert ((pred[:, :, r, :, condition] >= 0) == valid).all()
    archived = pd.read_csv(HERE.parent / "fixed_audio_learners_20261203/cells.csv").set_index(
        ["model", "source", "offset"])
    cell_rows, contrast_rows, group_rows = [], [], []
    for mi, model in enumerate(models):
        curves, groups = {}, {}
        for ci, condition in enumerate(conditions):
            array = pred[mi, :, :, :, ci]
            curves[condition] = np.stack([f1_curve(truth, p.reshape(-1, len(truth)), people, weights, len(labels))
                                          for p in array])
            native, common = curves[condition]
            gap = native - common
            low, high = np.percentile(gap[1:], [2.5, 97.5])
            cell_rows.append((model, condition, native[0], common[0], gap[0], low, high))
            groups[condition] = {key: grouped_rates(truth, array, values)
                                 for key, values in (("person", people), ("class", truth))}
        np.testing.assert_allclose(curves["shift_0"][:, 0], archived.loc[(model, "same", 0), ["native", "common_g"]],
                                   atol=1e-7, rtol=0)
        for high_cond, low_cond in CONTRASTS:
            delta = curves[high_cond] - curves[low_cond]
            gap = delta[0] - delta[1]
            lo, hi = np.percentile(gap[1:], [2.5, 97.5])
            counts = []
            for key in ("person", "class"):
                high_group, low_group = groups[high_cond][key], groups[low_cond][key]
                valid = np.isfinite(high_group) & np.isfinite(low_group)
                differ = high_group[valid] - low_group[valid]
                counts.extend([int((differ > 0).sum()), int((differ == 0).sum()), int((differ < 0).sum())])
                for k in np.flatnonzero(valid):
                    group_rows.append((model, high_cond, low_cond, key, k if key == "person" else labels[k],
                                       high_group[k], low_group[k], high_group[k] - low_group[k]))
            contrast_rows.append((model, high_cond, low_cond, delta[0, 0], delta[1, 0], gap[0], lo, hi, *counts))
    cells = pd.DataFrame(cell_rows, columns=["model", "condition", "native_f1", "common_g_f1", "gap_pp", "lo", "hi"])
    contrasts = pd.DataFrame(contrast_rows, columns=["model", "higher_exposure", "comparison",
        "native_change_pp", "common_g_change_pp", "gap_change_pp", "lo", "hi", "people_plus", "people_zero",
        "people_minus", "classes_plus", "classes_zero", "classes_minus"])
    grouped = pd.DataFrame(group_rows, columns=["model", "higher_exposure", "comparison", "group_type",
        "group", "higher_gap_pp", "comparison_gap_pp", "gap_change_pp"])
    cells.to_csv(HERE / "scores.csv", index=False, float_format="%.8f")
    contrasts.to_csv(HERE / "contrasts.csv", index=False, float_format="%.8f")
    grouped.to_csv(HERE / "group_contrasts.csv", index=False, float_format="%.8f")
    support.to_csv(HERE / "support.csv", float_format="%.8f")
    print(cells.pivot(index="condition", columns="model", values="gap_pp").round(3).to_string(), flush=True)
    print(contrasts.loc[contrasts.model == "extra8"].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        summarize()
