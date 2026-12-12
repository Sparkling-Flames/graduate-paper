"""Estimate the paired gain at equal acoustic distances from the two existing archives."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
MODELS = ("extra8", "extra128")
UNITS = ("native", "common_g")
OUTCOMES = [f"{model}_{unit}" for model in MODELS for unit in UNITS]
RESAMPLES = 20_000
BOOT_SEED = 20261210


def read_pairs():
    source = pd.read_csv(SOURCE / "audio_pairs.csv")
    key = ["rotation", "record"]
    partial, disjoint = [
        source.loc[source.condition == name].set_index(key, verify_integrity=True).sort_index()
        for name in ("shift_48", "shift_85")
    ]
    fixed = ["person", "class_id", "training_partition", "reference_start", "donor_record"]
    pd.testing.assert_frame_equal(partial[fixed], disjoint[fixed])
    assert np.array_equal(partial.donor_record, partial.index.get_level_values("record"))
    assert (partial.shared_frames == 36).all() and (disjoint.shared_frames == 0).all()
    delta_partial = partial.donor_start - partial.reference_start
    delta_disjoint = disjoint.donor_start - disjoint.reference_start
    assert (delta_partial.abs() == 48).all() and (delta_disjoint.abs() == 85).all()
    assert (np.sign(delta_partial) == np.sign(delta_disjoint)).all()
    assert (partial.distance > 0).all() and (disjoint.distance > 0).all()
    pairs = partial[["person", "class_id"]].copy()
    pairs["x"] = np.log(partial.distance / disjoint.distance)

    with np.load(SOURCE / "predictions.npz") as archive:
        predictions = archive["predictions"]
        conditions = archive["conditions"].tolist()
        np.testing.assert_array_equal(archive["models"], MODELS)
        np.testing.assert_array_equal(archive["units"], UNITS)
        np.testing.assert_array_equal(archive["seeds"], np.arange(1, 21))
        people, truth, record = (archive[k] for k in ("person", "truth", "record"))
    ids, inverse, windows = np.unique(record, return_inverse=True, return_counts=True)
    assert (windows == 2).all()
    rotations = range(predictions.shape[2])
    pd.testing.assert_index_equal(pairs.index, pd.MultiIndex.from_product([rotations, ids], names=key))
    for rotation in rotations:
        target = pairs.loc[rotation].loc[record]
        np.testing.assert_array_equal(target.person, people)
        np.testing.assert_array_equal(target.class_id, truth)
    for m, model in enumerate(MODELS):
        p36 = predictions[m, :, :, :, conditions.index("shift_48"), :]
        p0 = predictions[m, :, :, :, conditions.index("shift_85"), :]
        assert min(p36.min(), p0.min()) >= 0
        # Average the paired correctness changes over the same seeds, then the two target windows.
        change = 100 * ((p36 == truth).mean(axis=2) - (p0 == truth).mean(axis=2))
        for u, unit in enumerate(UNITS):
            pairs[f"{model}_{unit}"] = np.concatenate([
                np.bincount(inverse, weights=change[u, r]) / windows for r in rotations
            ])
    return pairs.reset_index()


def estimate(rows, method, bandwidth_pct):
    means, xmeans, xvars, xycovs = [], [], [], []
    for _, group in rows.groupby("person", sort=True):
        x = group.x.to_numpy()
        y = group[OUTCOMES].to_numpy()
        if method == "mean":
            means.append(y.mean(axis=0))
            continue
        bandwidth = np.log1p(bandwidth_pct / 100)
        w = 1 - np.abs(x) / bandwidth
        assert (w > 0).all()
        if method == "interpolate":
            # The line between each person's weighted left and right means crosses x=0.
            left, right = x < 0, x > 0
            assert left.any() and right.any() and not (x == 0).any()
            xl, xr = [np.average(x[side], weights=w[side]) for side in (left, right)]
            yl, yr = [np.average(y[side], axis=0, weights=w[side]) for side in (left, right)]
            means.append((xr * yl - xl * yr) / (xr - xl))
            continue
        assert method == "local_linear"
        w /= w.sum()
        xmean, ymean = w @ x, w @ y
        means.append(ymean)
        xmeans.append(xmean)
        xvars.append(w @ ((x - xmean) ** 2))
        xycovs.append((w * (x - xmean)) @ (y - ymean))

    n = len(means)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    counts = np.vstack([np.ones(n), draws])
    estimates = counts @ np.asarray(means) / n
    if method == "local_linear":
        # Person-specific intercepts at zero and a shared slope estimated from within-person variation.
        variation = counts @ np.asarray(xvars)
        assert (variation > 0).all()
        slopes = (counts @ np.asarray(xycovs)) / variation[:, None]
        estimates -= ((counts @ np.asarray(xmeans)) / n)[:, None] * slopes
    return estimates.reshape(-1, len(MODELS), len(UNITS))


def main():
    pairs = read_pairs()
    matched = pairs.loc[pairs.x.abs() < np.log(1.10)]
    roster = matched.person.unique()
    cohort = pairs.loc[pairs.person.isin(roster)]
    sides = matched.groupby("person").x.agg(["min", "max"])
    bilateral_ids = sides.index[(sides["min"] < 0) & (sides["max"] > 0)]
    bilateral = matched.loc[matched.person.isin(bilateral_ids)]
    assert (len(matched), len(roster), len(bilateral_ids)) == (385, 50, 39)
    analyses = [("all_for_matched_people", None, "mean", cohort),
                ("within_10pct", 10, "mean", matched)]
    for pct in (5, 10, 20):
        selected = cohort.loc[cohort.x.abs() < np.log1p(pct / 100)]
        analyses.append(("local_linear", pct, "local_linear", selected))
    analyses.extend([("local_linear_bilateral", 10, "local_linear", bilateral),
                     ("within_person_interpolation", 10, "interpolate", bilateral)])

    results, comparisons = [], []
    same_people_draws = {}
    for analysis, pct, method, rows in analyses:
        values = estimate(rows, method, pct)
        contrast = values[:, :, 0] - values[:, :, 1]
        if analysis in ("all_for_matched_people", "within_10pct") or (analysis, pct) == ("local_linear", 10):
            # estimate() reuses the same participant draws in sorted order for these three estimates.
            np.testing.assert_array_equal(np.sort(rows.person.unique()), np.sort(roster))
            same_people_draws[analysis] = contrast
        bounds = np.percentile(contrast[1:], [2.5, 97.5], axis=0)
        signs = rows.groupby("person").x.agg(["min", "max"])
        for m, model in enumerate(MODELS):
            results.append(dict(
                analysis=analysis, bandwidth_pct=pct, model=model,
                people=rows.person.nunique(), record_rotations=len(rows), records=rows.record.nunique(),
                classes=rows.class_id.nunique(), partial_closer=(rows.x < 0).sum(),
                equal_distance=(rows.x == 0).sum(), partial_farther=(rows.x > 0).sum(),
                people_with_both_signs=((signs["min"] < 0) & (signs["max"] > 0)).sum(),
                native_change_pp=values[0, m, 0], common_g_change_pp=values[0, m, 1],
                extra_native_gain_pp=contrast[0, m], lo95_pp=bounds[0, m], hi95_pp=bounds[1, m],
            ))
    table = pd.DataFrame(results)
    table.to_csv(HERE / "distance_at_zero.csv", index=False, float_format="%.8f")
    for first, second in (("all_for_matched_people", "local_linear"), ("local_linear", "within_10pct")):
        difference = same_people_draws[first] - same_people_draws[second]
        bounds = np.percentile(difference[1:], [2.5, 97.5], axis=0)
        for m, model in enumerate(MODELS):
            comparisons.append(dict(
                first=first, second=second, model=model, people=len(roster),
                difference_pp=difference[0, m], lo95_pp=bounds[0, m], hi95_pp=bounds[1, m],
            ))
    pd.DataFrame(comparisons).to_csv(HERE / "same_people_contrasts.csv", index=False, float_format="%.8f")
    print(table[["analysis", "bandwidth_pct", "model", "people", "record_rotations",
                 "extra_native_gain_pp", "lo95_pp", "hi95_pp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
