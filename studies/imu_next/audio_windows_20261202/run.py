"""Vary the support of MFCC summaries on fixed, real ExtraSensory recording pairs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_20261202"))
from review import fit_predict, prepare, stem, swap_sets


def summarize(frames):
    return np.concatenate([f(frames, axis=0) for f in (np.mean, np.std, np.min, np.max)])


def audio_blocks(cache, meta, full_context):
    samples = pd.read_csv(cache / "attoumi_sample.csv")
    available = np.zeros(len(meta), dtype=bool)
    short = np.zeros((len(meta), 3, 52))
    # All numeric rows are frames, including the first row in the released file.
    starts = np.ceil(np.arange(3) * 4 * 22050 / 1024).astype(int)
    ends = starts + 83
    assert np.all(ends[:-1] * 1024 + 2048 <= starts[1:] * 1024)
    assert np.all(ends * 1024 + 2048 <= (np.arange(3) + 1) * 4 * 22050)
    for record, frame in meta.groupby("record", sort=False):
        row = samples.iloc[record]
        path = cache / "attoumi_raw" / (stem(row.person, row.timestamp) + "_audio.dat")
        mfcc = pd.read_csv(path, header=None).dropna(axis=1).to_numpy()
        assert mfcc.shape[1] == 13 and np.isfinite(mfcc).all()
        np.testing.assert_allclose(summarize(mfcc), full_context[frame.index[0], :52],
                                   rtol=1e-10, atol=1e-10)
        if ends[-1] < len(mfcc):
            short[frame.index] = [summarize(mfcc[s:s+84]) for s in starts]
            available[frame.index] = True
    return short, available


def restrict(meta, available):
    original_test, original_plans = swap_sets(meta)
    groups = meta.iloc[original_test][["person", "label"]].copy()
    groups["ok"] = available[original_test]
    retain_test = groups.groupby(["person", "label"]).ok.transform("all").to_numpy()
    test = original_test[retain_test]
    rejected = meta.record.iloc[original_test[~retain_test]].unique()
    keep_train = available & ~meta.record.isin(rejected).to_numpy()
    plans = []
    for train, seen in original_plans:
        train = train[keep_train[train]]
        seen = seen[retain_test]
        assert set(train).isdisjoint(test)
        assert np.array_equal(meta.record.iloc[test].isin(meta.record.iloc[train]), seen)
        plans.append((train, seen))
    keys = ["person", "label", "win", "platform"]
    pd.testing.assert_series_equal(*(meta.iloc[t][keys].value_counts().sort_index() for t, _ in plans))
    assert meta.label.iloc[test].nunique() == 15 and np.all(plans[0][1] != plans[1][1])
    return test, plans


def coverage(audio, meta, test, plans):
    # Exact row identity, restricted to audio columns; np.unique checks all 52 values.
    _, keys = np.unique(audio, axis=0, return_inverse=True)
    records = meta.record.to_numpy()
    counts = {"same": [0, 0, 0], "other": [0, 0, 0]}
    for train, seen in plans:
        sources = {}
        for row in train:
            sources.setdefault(keys[row], set()).add(records[row])
        for row, same in zip(test, seen):
            matches = sources.get(keys[row], set())
            group = counts["same" if same else "other"]
            group[0] += 1
            group[1] += bool(matches)
            group[2] += bool(matches - {records[row]})
    return counts


def bootstrap_curve(y, pred, person, weights, classes):
    def by_person(label, ids):
        return np.bincount(ids * classes + label, minlength=weights.shape[1] * classes).reshape(-1, classes)
    correct = y == pred
    tp = weights @ by_person(y[correct], person[correct])
    denom = weights @ (by_person(y, person) + by_person(pred, person))
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0).mean(axis=1)


def run(cache):
    with parallel_backend("threading"):
        meta, features = prepare(cache)
    short, available = audio_blocks(cache, meta, features["context"])
    test, plans = restrict(meta, available)
    y, labels = pd.factorize(meta.label, sort=True)
    people, person_idx = np.unique(meta.person.iloc[test], return_inverse=True)
    weights = np.random.default_rng(2718).multinomial(
        len(people), np.repeat(1 / len(people), len(people)), size=2000)
    print("Test windows, people, records, unique training counts:", len(test), len(people),
          meta.record.iloc[test].nunique(), [len(t) for t, _ in plans], flush=True)
    info = dict(source_recordings=meta.record.nunique(), audio_eligible_recordings=meta.record[available].nunique(),
                people=len(people), test_recordings=meta.record.iloc[test].nunique(), test_windows=len(test),
                train_windows_each=len(plans[0][0]), common_background_windows=len(np.intersect1d(plans[0][0], plans[1][0])),
                classes=len(labels))
    pd.DataFrame([info]).to_csv(HERE / "support.csv", index=False)
    scores, matches, curves = [], [], {}
    for recipe in ("whole", "repeat", "separate"):
        for rotation in range(1 if recipe == "whole" else 3):
            if recipe == "whole":
                audio = features["context"][:, :52]
            elif recipe == "repeat":
                audio = short[:, rotation]
            else:
                audio = short[np.arange(len(meta)), (meta.win.to_numpy() + rotation) % 3]
            for condition, counts in coverage(audio, meta, test, plans).items():
                matches.append((recipe, rotation, condition, *counts))
            for unit in ("native", "common_g"):
                x = np.column_stack([features["acc_" + unit], audio, features["context"][:, -1]])
                for seed in range(1, 21):
                    preds = np.empty((2, len(test)), int)
                    for train, seen in plans:
                        predictions = fit_predict(x, y, train, test, seed)
                        preds[0, seen] = predictions[seen]
                        preds[1, ~seen] = predictions[~seen]
                    for condition, pred in zip(("same", "other"), preds):
                        score = f1_score(y[test], pred, average="macro", labels=np.arange(len(labels)))
                        scores.append((recipe, rotation, unit, seed, condition, score))
                        key = (recipe, rotation, unit, condition)
                        curves[key] = curves.get(key, 0) + bootstrap_curve(
                            y[test], pred, person_idx, weights, len(labels)) / 20
    df = pd.DataFrame(scores, columns=["recipe", "rotation", "unit", "seed", "condition", "macro_f1"])
    df.to_csv(HERE / "scores.csv", index=False)
    pd.DataFrame(matches, columns=["recipe", "rotation", "condition", "test_windows",
                                   "matched_audio", "matched_another_record"]).to_csv(HERE / "matches.csv", index=False)
    cells = df.groupby(["recipe", "rotation", "condition", "unit"]).macro_f1.mean().unstack("unit") * 100
    cells["gain_pp"] = cells.common_g - cells.native
    cells.to_csv(HERE / "cells.csv")
    print(cells.round(2).to_string(), flush=True)
    shifts = {}
    for recipe in ("whole", "repeat", "separate"):
        rotations = range(1 if recipe == "whole" else 3)
        shifts[recipe] = np.mean([(curves[recipe, r, "common_g", "other"] - curves[recipe, r, "native", "other"])
                                  - (curves[recipe, r, "common_g", "same"] - curves[recipe, r, "native", "same"])
                                  for r in rotations], axis=0)
    shifts["separate_minus_repeat"] = shifts["separate"] - shifts["repeat"]
    bounds = [(name, *np.percentile(100 * values, [2.5, 97.5])) for name, values in shifts.items()]
    pd.DataFrame(bounds, columns=["condition", "low_pp", "high_pp"]).to_csv(HERE / "intervals.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
