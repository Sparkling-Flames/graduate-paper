"""Decompose contextual gains and check unit-induced changes on the original paired predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
IMU = HERE.parents[1] / "imu_next"
AUDIO = IMU / "fixed_audio_learners_20261203"
MODELS = ("extra8", "extra128", "rbf", "rbf_by_platform")
SIDES = ("same", "other")


def class_scores(truth, predictions, classes):
    confusion = np.bincount(truth * classes + predictions, minlength=classes**2).reshape(classes, classes)
    totals = confusion.sum(0) + confusion.sum(1)
    return np.divide(200 * confusion.diagonal(), totals, out=np.zeros(classes), where=totals > 0)


def iphone_intervals(truth, person_ids, predictions):
    """Resample original people jointly across all unit, audio and fitting conditions."""
    _, person = np.unique(person_ids, return_inverse=True)
    n = int(person.max()) + 1
    classes = len(np.unique(truth))
    draws = np.random.default_rng(2718).multinomial(n, np.full(n, 1 / n), size=2000)
    weights = np.vstack([np.ones(n, int), draws])
    grid = np.zeros((2, 3, len(weights)))
    for unit, fit, block in np.ndindex(predictions.shape[:-1]):
        pred = predictions[unit, fit, block]
        joint = np.bincount((person * classes + truth) * classes + pred, minlength=n * classes**2)
        counts = joint.reshape(n, classes, classes)
        correct = weights @ counts.diagonal(axis1=1, axis2=2)
        totals = weights @ (counts.sum(axis=1) + counts.sum(axis=2))
        curves = np.divide(200 * correct, totals, out=np.zeros_like(correct, float), where=totals > 0)
        grid[unit, block] += curves.mean(axis=1) / predictions.shape[1]
    gain = grid[1] - grid[0]
    unused = gain[1:].mean(axis=0)
    return [(name, values[0], *np.percentile(values[1:], [2.5, 97.5]))
            for name, values in (("reference", gain[0]), ("unused_mean", unused),
                                 ("reference_minus_unused", gain[0] - unused))]


def summarize():
    sample = pd.read_csv(AUDIO / "test_index.csv")
    published = pd.read_csv(AUDIO / "cells.csv").set_index(["model", "source", "offset"])
    published_platform = pd.read_csv(AUDIO / "by_platform.csv").set_index(["model", "platform", "source", "offset"])
    posture = IMU / "fixed_posture_20261203"
    published_posture = pd.read_csv(posture / "cells.csv").set_index(["side", "offset"])
    main_rows, class_rows, platform_rows, intervals = [], [], [], []
    for model in (*MODELS, "posture8"):
        is_audio = model != "posture8"
        archive = AUDIO / (model + ".npz") if is_audio else posture / "predictions.npz"
        with np.load(archive) as d:
            truth = d["truth"].astype(int)
            person = d["person"]
            # Pool numerically only after computing a score for each block allocation and seed.
            predictions = d["predictions"].reshape(2, -1, 2, 3, len(truth))
        classes = len(np.unique(truth))
        groups = {"all": np.ones(len(truth), dtype=bool)}
        if is_audio:
            np.testing.assert_array_equal(truth, sample.class_id)
            np.testing.assert_array_equal(person, sample.person)
            groups.update({p: sample.platform.eq(p).to_numpy() for p in ("iphone", "android")})
        for subset, mask in groups.items():
            selected = predictions[..., mask]
            if subset == "iphone" and model in ("extra8", "extra128"):
                estimates = iphone_intervals(truth[mask], person[mask], selected[:, :, 0])
                intervals.extend((model, *row) for row in estimates)
            scores = np.empty((2, 2, 3, classes))
            for unit, side, block in np.ndindex(scores.shape[:3]):
                scores[unit, side, block] = np.mean([
                    class_scores(truth[mask], result, classes) for result in selected[unit, :, side, block]
                ], axis=0)
            for side, source in enumerate(SIDES):
                original, common = scores[:, side].mean(axis=-1)
                if subset == "all":
                    reference = (published.loc[(model, source)][["native","common_g"]] if is_audio else
                                 published_posture.loc[side][["mixed","common_g"]])
                else:
                    reference = published_platform.loc[(model, subset, source)][["native","common_g"]]
                np.testing.assert_allclose([original, common], reference.sort_index().to_numpy().T,
                                           atol=1e-8, rtol=0)
                orig_boost = original[0] - original[1:].mean()
                common_boost = common[0] - common[1:].mean()
                main_rows.append([model, subset, source, len(np.unique(person[mask])), mask.sum(),
                                  *[original[1:].mean(), original[0], orig_boost],
                                  *[common[1:].mean(), common[0], common_boost],
                                  common_boost - orig_boost])
                if subset == "all" and is_audio:
                    by_class = scores[:, side, 0] - scores[:, side, 1:].mean(axis=1)
                    for cls in range(classes):
                        label = sample.loc[sample.class_id.eq(cls), "label"].iloc[0]
                        class_rows.append([model, source, label, (truth == cls).sum(), *by_class[:, cls],
                                           by_class[1, cls] - by_class[0, cls]])
                if subset != "all":
                    for block_type, offsets in (("reference", [0]), ("unused_mean", [1, 2])):
                        first = np.take(selected[0, :, side], offsets, axis=1)
                        second = np.take(selected[1, :, side], offsets, axis=1)
                        corrected = ((first != truth[mask]) & (second == truth[mask])).sum(axis=-1).mean()
                        spoiled = ((first == truth[mask]) & (second != truth[mask])).sum(axis=-1).mean()
                        changed = (first != second).sum(axis=-1).mean()
                        platform_rows.append([model, subset, source, block_type, mask.sum(),
                                              changed, corrected, spoiled, common[offsets].mean() - original[offsets].mean()])
    pd.DataFrame(main_rows, columns=[
        "model", "test_platform", "training_source", "people", "windows",
        "original_unused", "original_reference", "original_reference_minus_unused_pp",
        "common_g_unused", "common_g_reference", "common_g_reference_minus_unused_pp",
        "common_minus_original_context_gain_pp",
    ]).to_csv(HERE / "context_gains.csv", index=False, float_format="%.6f")
    pd.DataFrame(platform_rows, columns=[
        "model", "test_platform", "training_source", "audio", "windows_per_comparison",
        "mean_changed_label", "mean_wrong_to_correct", "mean_correct_to_wrong", "common_g_minus_original_macro_f1_pp",
    ]).to_csv(HERE / "platform_predictions.csv", index=False, float_format="%.6f")
    pd.DataFrame(class_rows, columns=[
        "model", "training_source", "class", "windows", "original_reference_minus_unused_pp",
        "common_g_reference_minus_unused_pp", "common_minus_original_context_gain_pp",
    ]).to_csv(HERE / "class_gains.csv", index=False, float_format="%.6f")
    pd.DataFrame(intervals, columns=["model", "same_recording_audio", "gain_pp", "low_pp", "high_pp"]).to_csv(
        HERE / "iphone_intervals.csv", index=False, float_format="%.6f")


def check_wifi():
    rows = []
    for cohort in ("hips", "radio"):
        root = IMU / "shl_natural_context_20261203" / cohort
        for fields, folder in ((1, root), (6, root / "wifi_six")):
            with np.load(folder / "matched_predictions.npz") as saved:
                y, original = saved["truth"].astype(int), saved["predictions"]
            np.testing.assert_array_equal(np.unique(y), np.arange(1, 9))
            with np.load(folder / "fixed_substitution.npz") as saved:
                np.testing.assert_array_equal(y, saved["truth"])
                swapped = saved["predictions"]
            same = pd.read_csv(folder / "matched_support.csv").different_update_same_value.to_numpy()
            np.testing.assert_array_equal(original[0], swapped[0])
            np.testing.assert_array_equal(original[..., same], swapped[..., same])
            cells = pd.read_csv(folder / "matched_cells.csv").set_index(["wifi", "exposure"])
            for mode, name in enumerate(("published", "converted", "rms")):
                for side, exposure in enumerate(("seen", "unseen")):
                    points = [np.mean([class_scores(y - 1, pred - 1, 8).mean() for pred in values])
                              for values in (original[0, mode, side], original[1, mode, side],
                                             swapped[1, mode, side])]
                    np.testing.assert_allclose(points[:2], [cells.at[(w, exposure), name] for w in (0, 1)],
                                               atol=1e-8, rtol=0)
                    changed = original[1, mode, side] != swapped[1, mode, side]
                    rows.append([cohort, fields, name, exposure, len(y), (~same).sum(),
                                 *points, points[1] - points[0], points[2] - points[1],
                                 changed.any(axis=0).sum(), changed.sum(), changed.size])
    pd.DataFrame(rows, columns=["cohort", "wifi_fields", "fast_representation", "training_exposure", "windows",
                                "windows_different_wifi", "without_wifi", "with_wifi", "substituted_wifi",
                                "with_minus_without_pp", "substituted_minus_original_pp",
                                "targets_ever_changed", "changed_predictions", "total_predictions"]).to_csv(
        HERE / "wifi_effects.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        summarize()
        check_wifi()
