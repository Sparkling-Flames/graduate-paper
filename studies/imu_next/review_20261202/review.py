"""Test the review's time-matched RMS result in the full classifier and a paired recording swap."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "classifier"))
from classify import load_private, split_sets
from extract import feature_function, stem

REVIEW = "52ec77919f8129867bec91ec17a6f4c18a313f4f"
TIME_DIR = "studies/reviewer_audit_20261202/time_unit"


def review_table(name):
    # Keep the published input reachable in a single-branch checkout or source
    # archive. Other historical tables retain the original Git fallback.
    archived = HERE / "reference" / name
    if archived.is_file():
        data = archived.read_bytes()
    else:
        data = subprocess.check_output(["git", "show", f"{REVIEW}:{TIME_DIR}/{name}"], cwd=HERE)
    return pd.read_csv(BytesIO(data))


def timed_features(path, platform, author_features):
    raw = np.loadtxt(path)
    times = raw[:, 0] - raw[0, 0]
    within = times <= 12
    if (len(raw) < 600 or not np.isfinite(raw).all() or np.any(np.diff(times) <= 0)
            or times[-1] < 12 or np.diff(times[within]).max(initial=0) > .15):
        return None
    grid = np.arange(1200) / 100
    interpolated = np.column_stack([np.interp(grid, times[within], axis[within])
                                    for axis in raw[:, 1:].T])
    values = resample_poly(interpolated, 1, 5, axis=0, padtype="line")
    frame = pd.DataFrame(values, columns=["X", "Y", "Z"])
    factor = 1 / 9.80665 if platform == "android" else 1.
    windows = {"native": [], "common_g": [], "rms": []}
    for start in range(0, 240, 80):
        end = start + 80
        rms = np.sqrt(np.mean(values[start:end] ** 2))
        for mode, data in [("native", frame), ("common_g", frame * factor), ("rms", frame / rms)]:
            windows[mode].append(author_features(data, start, end).iloc[0].to_numpy())
    return windows


def prepare(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    fn = feature_function(cache)
    pieces = Parallel(n_jobs=4)(
        delayed(timed_features)(cache / "attoumi_raw" / (stem(row.person, row.timestamp) + "_acc.dat"),
                                row.platform, fn) for row in sample.itertuples())
    ids = [i for i, part in enumerate(pieces) if part is not None]
    source, prior_inputs, _ = load_private(cache)
    used = source[source.record.isin(ids) & source.win.lt(3)].sort_values(["record", "win"])
    context = prior_inputs["context_only"][used.index]
    meta = used.drop(columns="span_seconds").reset_index(drop=True)
    archived = review_table("window_inventory.csv")
    pd.testing.assert_frame_equal(meta[archived.columns], archived)
    features = {"context": context}
    for mode in ("native", "common_g", "rms"):
        acc = np.concatenate([pieces[i][mode] for i in ids])
        assert np.isfinite(acc).all() and acc.shape == (len(meta), 66)
        features["acc_" + mode] = acc
        features["full_" + mode] = np.column_stack([acc, context])
    return meta, features


def swap_sets(meta):
    records = meta.drop_duplicates("record")
    rng = np.random.default_rng(917)
    chosen = {}
    for _, group in records.groupby(["person", "label"], sort=True):
        if len(group) >= 2:
            first, second = rng.choice(np.sort(group.record), 2, replace=False)
            slot = rng.integers(3)
            chosen[first] = (0, slot)
            chosen[second] = (1, slot)
    selected = meta.record.isin(chosen)
    side = meta.record.map({r: value[0] for r, value in chosen.items()})
    anchor = meta.win.eq(meta.record.map({r: value[1] for r, value in chosen.items()}))
    targets = np.flatnonzero(selected & ~anchor)
    plans = []
    for k in (0, 1):
        train = np.flatnonzero(~selected | (anchor & side.eq(k)))
        plans.append((train, side.iloc[targets].eq(k).to_numpy()))
        assert set(train).isdisjoint(targets)
        assert np.array_equal(meta.record.iloc[targets].isin(meta.record.iloc[train]), plans[k][1])
    cols = ["person", "platform", "label", "win"]
    pd.testing.assert_frame_equal(meta.iloc[plans[0][0]][cols].value_counts().sort_index().to_frame(),
                                  meta.iloc[plans[1][0]][cols].value_counts().sort_index().to_frame())
    assert not (plans[0][1] == plans[1][1]).any()
    return targets, plans


def fit_predict(x, y, train, test, seed):
    model = ExtraTreesClassifier(n_estimators=8, criterion="entropy", class_weight="balanced",
                                 max_features="sqrt", random_state=seed)
    return model.fit(x[train], y[train]).predict(x[test])


def seed_predictions(meta, inputs, splits, swap, seed):
    y = meta.label.to_numpy()
    scores, participants = [], []
    labels = np.unique(y)

    def score(split, method, indices, prediction):
        truth = y[indices]
        scores.append((seed, split, method, len(indices), meta.person.iloc[indices].nunique(),
                       f1_score(truth, prediction, average="macro", labels=labels, zero_division=0),
                       accuracy_score(truth, prediction)))
        if method.startswith("full_") and split in ("to_android", "to_iphone", "sibling", "other_record"):
            ids = meta.person.iloc[indices].to_numpy()
            for person in np.unique(ids):
                match = ids == person
                correct = match & (truth == prediction)
                tp = np.bincount(truth[correct], minlength=len(labels))
                denom = np.bincount(truth[match], minlength=len(labels)) + np.bincount(prediction[match], minlength=len(labels))
                participants.append((seed, split, method, person, tp, denom))

    for method, x in inputs.items():
        if method != "context":
            pooled = np.full(len(y), -1)
            for split, train, test in splits:
                prediction = fit_predict(x, y, train, test, seed)
                if split.startswith("official"):
                    pooled[test] = prediction
                else:
                    score(split, method, test, prediction)
            assert (pooled >= 0).all()
            score("official_pooled", method, np.arange(len(y)), pooled)
        if method.startswith("full_") or method == "context":
            test, plans = swap
            sibling, other = np.empty(len(test), int), np.empty(len(test), int)
            for train, same_record in plans:
                pred = fit_predict(x, y, train, test, seed)
                sibling[same_record] = pred[same_record]
                other[~same_record] = pred[~same_record]
            score("sibling", method, test, sibling)
            score("other_record", method, test, other)
    return scores, participants


def bootstrap(participants):
    data = pd.DataFrame(participants, columns=["seed", "split", "method", "person", "tp", "denom"])
    curves = {}
    for split, group in data.groupby("split"):
        people = np.sort(group.person.unique())
        rng = np.random.default_rng(2718)
        weights = rng.multinomial(len(people), np.repeat(1 / len(people), len(people)), size=2000)
        for method, seeds in group.groupby("method"):
            total = np.zeros(len(weights))
            for _, sample in seeds.groupby("seed"):
                sample = sample.set_index("person").loc[people]
                twice_tp = 2 * (weights @ np.stack(sample.tp))
                denom = weights @ np.stack(sample.denom)
                total += np.divide(twice_tp, denom, out=np.zeros_like(denom, dtype=float),
                                   where=denom > 0).mean(axis=1)
            curves[split, method] = total / seeds.seed.nunique()
    effects = {}
    for split in sorted(data.split.unique()):
        for a, b in [("full_common_g", "full_native"), ("full_rms", "full_common_g")]:
            effects[split, a + "_minus_" + b] = curves[split, a] - curves[split, b]
    for a, b in [("full_common_g", "full_native"), ("full_rms", "full_common_g")]:
        contrast = a + "_minus_" + b
        effects["sibling_minus_other", contrast] = effects["sibling", contrast] - effects["other_record", contrast]
    return [(split, comparison, *np.quantile(values, [.025, .975]))
            for (split, comparison), values in effects.items()]


def main(cache):
    meta, inputs = prepare(cache)
    meta["label"] = pd.factorize(meta.label, sort=True)[0]
    splits = list(split_sets(meta))
    test, plans = swap_sets(meta)
    print("Matched inventory", len(meta), meta.record.nunique(), meta.person.nunique(), flush=True)
    print("Paired swap", len(test), meta.record.iloc[test].nunique(), meta.person.iloc[test].nunique(),
          meta.label.iloc[test].nunique(), len(plans[0][0]), flush=True)
    runs = Parallel(n_jobs=4, max_nbytes=None)(delayed(seed_predictions)(meta, inputs, splits, (test, plans), seed)
                              for seed in range(1, 21))
    results = pd.DataFrame([row for scores, _ in runs for row in scores],
                           columns=["seed","split","method","windows","people","macro_f1","accuracy"])
    results.to_csv(HERE / "paired_scores.csv", index=False, float_format="%.9f")
    bounds = bootstrap([row for _, stats in runs for row in stats])
    pd.DataFrame(bounds, columns=["split", "contrast", "low", "high"]).to_csv(
        HERE / "participant_intervals.csv", index=False, float_format="%.9f")
    print(results.groupby(["split","method"]).macro_f1.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
