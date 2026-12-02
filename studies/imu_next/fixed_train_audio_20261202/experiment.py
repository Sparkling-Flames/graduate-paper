"""Fixed-training audio substitution on real ExtraSensory pairs. See protocol.md."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audio_windows_20261202"))
from run import audio_blocks, bootstrap_curve, restrict
from review import fit_predict, review_table
from classify import load_private
from extract import feature_function, stem

UNITS = ("native", "common_g")
SOURCES = ("same", "other")
SEEDS = range(1, 21)


def window_values(raw, slot):
    times = raw[:, 0] - raw[0, 0]
    start = 4 * slot
    keep = (times >= start) & (times < start + 4)
    assert keep.sum() >= 2
    grid = start + np.arange(400) / 100
    interpolated = np.column_stack([np.interp(grid, times[keep], axis[keep]) for axis in raw[:, 1:].T])
    return resample_poly(interpolated, 1, 5, axis=0, padtype="line")


def inputs(cache):
    meta = review_table("window_inventory.csv")
    source, prior, _ = load_private(cache)
    idx = source.set_index(["record", "win"]).index.get_indexer(meta.set_index(["record", "win"]).index)
    assert (idx >= 0).all()
    pd.testing.assert_frame_equal(meta, source.iloc[idx][meta.columns].reset_index(drop=True))
    context = prior["context_only"][idx]
    audio, eligible = audio_blocks(cache, meta, context)
    test, plans = restrict(meta, eligible)
    assert len(test) == 1236 and all(len(train) == 1224 for train, _ in plans)
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    extract = feature_function(cache)
    acceleration = {unit: np.full((len(meta), 66), np.nan) for unit in UNITS}
    used = np.unique(np.concatenate([test] + [train for train, _ in plans]))
    for record, rows in meta.iloc[used].groupby("record"):
        item = sample.iloc[record]
        raw = np.loadtxt(cache / "attoumi_raw" / (stem(item.person, item.timestamp) + "_acc.dat"))
        for i, slot in rows.win.items():
            frame = pd.DataFrame(window_values(raw, slot), columns=["X", "Y", "Z"])
            native = extract(frame, 0, 80).iloc[0].to_numpy()
            acceleration["native"][i] = native
            acceleration["common_g"][i] = (extract(frame / 9.80665, 0, 80).iloc[0].to_numpy()
                                            if item.platform == "android" else native)
    assert all(np.isfinite(x[used]).all() for x in acceleration.values())
    return meta, acceleration, audio, context[:, -1], test, plans


def experiment(cache):
    meta, acc, audio, latitude, test, plans = inputs(cache)
    y, labels = pd.factorize(meta.label, sort=True)
    people, person = np.unique(meta.person.iloc[test], return_inverse=True)
    assert len(people) == 55 and len(labels) == 15
    # Two scored windows per recording. The remaining slot is its designated anchor.
    slots = meta.iloc[test].groupby("record").win
    assert (slots.nunique() == 2).all()
    anchor = (3 - slots.transform("sum")).to_numpy()
    shape = (len(UNITS), 3, len(SEEDS), len(SOURCES), 3, len(test))
    preds = np.full(shape, -1, dtype=np.int8)
    match_rows = []
    for rotation in range(3):
        for plan_id, (train, seen) in enumerate(plans):
            train_audio = audio[train, (meta.win.to_numpy()[train] + rotation) % 3]
            train_keys = {tuple(row) for row in train_audio}
            alternatives = [audio[test, (anchor + rotation + offset) % 3] for offset in range(3)]
            for offset, block in enumerate(alternatives):
                matches = np.array([tuple(row) in train_keys for row in block])
                for source, mask in zip(SOURCES, (seen, ~seen)):
                    match_rows.append((rotation, plan_id, source, offset, mask.sum(), matches[mask].sum()))
                assert np.array_equal(matches, seen & (offset == 0))
            for u, unit in enumerate(UNITS):
                train_x = np.column_stack([acc[unit][train], train_audio, latitude[train]])
                test_x = [np.column_stack([acc[unit][test], block, latitude[test]]) for block in alternatives]
                x = np.vstack([train_x, *test_x])
                for k, seed in enumerate(SEEDS):
                    # Existing estimator fits once, then predicts all three variants in one call.
                    p = fit_predict(x, y[train], np.arange(len(train)), np.arange(len(train), len(x)), seed)
                    for side, mask in enumerate((seen, ~seen)):
                        preds[u, rotation, k, side][:, mask] = p.reshape(3, -1)[:, mask]
        print("Completed rotation", rotation, flush=True)
    assert preds.min() >= 0
    pd.DataFrame(match_rows, columns=["rotation", "plan", "source", "offset", "windows", "matches"]).to_csv(
        HERE / "matches.csv", index=False)
    np.savez_compressed(HERE / "predictions.npz", predictions=preds, truth=y[test], person=person)
    summarize(preds, y[test], person)


def summarize(preds, truth, person):
    n = len(np.unique(person))
    weights = np.random.default_rng(2718).multinomial(n, np.repeat(1 / n, n), size=2000)
    classes = len(np.unique(truth))
    curves = np.zeros((2, 2, 3, len(weights)))
    scores = []
    for u, r, k, side, offset in np.ndindex(preds.shape[:-1]):
        p = preds[u, r, k, side, offset]
        scores.append((UNITS[u], r, k + 1, SOURCES[side], offset,
                       f1_score(truth, p, average="macro", labels=np.arange(classes), zero_division=0)))
        curves[u, side, offset] += bootstrap_curve(truth, p, person, weights, classes) / (3 * len(SEEDS))
    df = pd.DataFrame(scores, columns=["unit", "rotation", "seed", "source", "offset", "macro_f1"])
    df.to_csv(HERE / "scores.csv", index=False)
    cells = df.groupby(["source", "offset", "unit"]).macro_f1.mean().unstack() * 100
    cells["gain_pp"] = cells.common_g - cells.native
    cells.to_csv(HERE / "cells.csv")
    gains = 100 * (curves[1] - curves[0])
    shared_minus_unused = gains[:, 0] - gains[:, 1:].mean(axis=1)
    delta = np.array([cells.loc[(s, 0), "gain_pp"] - cells.loc[s, "gain_pp"].iloc[1:].mean() for s in SOURCES])
    contrasts = []
    for name, value, boot in zip((*SOURCES, "same_minus_other"), (*delta, delta[0] - delta[1]),
                                  (*shared_minus_unused, shared_minus_unused[0] - shared_minus_unused[1])):
        contrasts.append((name, value, *np.percentile(boot, [2.5, 97.5])))
    pd.DataFrame(contrasts, columns=["source", "effect_pp", "low_pp", "high_pp"]).to_csv(
        HERE / "contrasts.csv", index=False)
    print(cells.to_string(), contrasts, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        experiment(Path(sys.argv[1]))

