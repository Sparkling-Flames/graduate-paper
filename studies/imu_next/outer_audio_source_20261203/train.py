"""Cross the source of the training anchor and its whole-record audio."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from outer_record_choice_20261203.experiment import MODES, SEEDS, fit_predict, prepare

CELLS = ("same_same", "same_other", "other_same", "other_other")
AUDIO = slice(66, 118)
PRIOR = HERE.parent / "outer_record_choice_20261203"


def public_ids(meta, groups, background, y):
    triples = meta.loc[~background]
    # Keep the original public IDs. Append IDs for background-only items.
    records = list(triples.record.unique()) + list(meta.loc[background, "record"].unique())
    people = sorted(triples.person.unique()) + sorted(set(meta.person) - set(triples.person))
    record = meta.record.map({v: i for i, v in enumerate(records)}).to_numpy()
    person = meta.person.map({v: i for i, v in enumerate(people)}).to_numpy()
    folds = {r: f for f in range(3) for r in groups[:, f]}
    check = pd.DataFrame(dict(record=record[~background], person=person[~background],
                              class_id=y[~background], window=triples.win.to_numpy(),
                              outer_fold=triples.record.map(folds).to_numpy()))
    pd.testing.assert_frame_equal(check, pd.read_csv(PRIOR / "test_index.csv"))
    return record, person


def train(cache):
    started = perf_counter()
    meta, features, groups, background, anchor, y, labels = prepare(cache)
    assert groups.shape == (277, 3) and background.sum() == 276 and len(labels) == 15
    record, person = public_ids(meta, groups, background, y)
    win = meta.win.to_numpy()
    raw_record = meta.record.to_numpy()
    anchor_rows = dict(zip(raw_record[anchor], np.flatnonzero(anchor)))
    base_audio = features["native"][:, AUDIO]
    assert all(x.shape == (len(meta), 119) and np.array_equal(x[:, AUDIO], base_audio)
               for x in features.values())
    # A public integer represents an entire, numerically identical 52-value row.
    _, content = np.unique(base_audio, axis=0, return_inverse=True)
    content = pd.factorize(content)[0]
    assert (pd.DataFrame(dict(record=record, content=content))
            .groupby("record").content.nunique().eq(1).all())
    predictions = np.full((3, 4, len(MODES), len(SEEDS), 1108), -1, np.int8)
    truth = np.empty((3, 1108), np.int8)
    index_rows, provenance = [], []
    for fold in range(3):
        outer, left, right = (groups[:, (fold + offset) % 3] for offset in range(3))
        pair = dict(zip(left, right))
        pair.update(zip(right, left))
        inner = np.flatnonzero(np.isin(raw_record, list(pair)) & ~anchor)
        assert len(inner) == 1108
        truth[fold] = y[inner]
        paired_anchors = np.array([anchor_rows[pair[r]] for r in raw_record[inner]])
        index_rows.append(pd.DataFrame(dict(fold=fold, position=np.arange(len(inner)),
                                            person=person[inner], record=record[inner],
                                            window=win[inner], class_id=y[inner],
                                            pair_record=record[paired_anchors],
                                            anchor_window=win[paired_anchors],
                                            audio_content=content[inner])))
        for side, exposed in (("left", left), ("right", right)):
            train_idx = np.flatnonzero(background | (np.isin(raw_record, exposed) & anchor))
            is_anchor = anchor[train_idx]
            own_rows = train_idx[is_anchor]
            other_rows = np.array([anchor_rows[pair[r]] for r in raw_record[own_rows]])
            np.testing.assert_array_equal(meta.iloc[own_rows][["person", "label", "platform", "win"]],
                                          meta.iloc[other_rows][["person", "label", "platform", "win"]])
            assert len(own_rows) == 277 and len(train_idx) == 553
            assert not np.intersect1d(inner, train_idx).size
            assert not np.isin(raw_record[np.r_[inner, train_idx, other_rows]], outer).any()
            same_anchor = np.isin(raw_record[inner], raw_record[own_rows])
            assert same_anchor.sum() == 554
            for source in ("own", "paired"):
                donor = train_idx.copy()
                if source == "paired":
                    donor[is_anchor] = other_rows
                same_audio = np.isin(raw_record[inner], raw_record[donor])
                # Coding follows the two source relations independently for each target.
                cell = 2 * (~same_anchor).astype(int) + (~same_audio).astype(int)
                changed = np.count_nonzero(base_audio[train_idx] != base_audio[donor], axis=1)
                provenance.append(pd.DataFrame(dict(
                    fold=fold, side=side, source=source, train_position=np.arange(len(train_idx)),
                    role=np.where(is_anchor, "anchor", "background"), person=person[train_idx],
                    record=record[train_idx], window=win[train_idx], class_id=y[train_idx],
                    audio_donor_record=record[donor], audio_donor_window=win[donor],
                    original_audio_content=content[train_idx], train_audio_content=content[donor],
                    audio_changed_columns=changed)))
                for m, mode in enumerate(MODES):
                    original = features[mode]
                    x = original
                    if source == "paired":
                        x = original.copy()
                        x[own_rows, AUDIO] = original[other_rows, AUDIO]
                        np.testing.assert_array_equal(x[~np.isin(np.arange(len(meta)), own_rows)],
                                                      original[~np.isin(np.arange(len(meta)), own_rows)])
                        np.testing.assert_array_equal(x[own_rows, :66], original[own_rows, :66])
                        np.testing.assert_array_equal(x[own_rows, -1], original[own_rows, -1])
                    np.testing.assert_array_equal(x[train_idx, AUDIO], base_audio[donor])
                    for k, seed in enumerate(SEEDS):
                        p = fit_predict(x, y, train_idx, inner, seed)
                        for c in np.unique(cell):
                            target = np.flatnonzero(cell == c)
                            out = predictions[fold, c, m, k]
                            assert (out[target] == -1).all()
                            out[target] = p[target]
        print(f"Completed fold {fold}, elapsed {perf_counter() - started:.1f}s", flush=True)
    assert (predictions >= 0).all()
    # Cross-check every seed on both original diagonal conditions before archiving.
    previous = pd.read_csv(PRIOR / "scores.csv").set_index(["fold", "mode", "seed"])
    for f, m, k in np.ndindex(3, len(MODES), len(SEEDS)):
        old = previous.loc[(f, MODES[m], SEEDS[k])]
        for c, column in ((0, "inner_same_pct"), (3, "inner_other_pct")):
            score = 100 * f1_score(truth[f], predictions[f, c, m, k], labels=np.arange(15),
                                   average="macro", zero_division=0)
            np.testing.assert_allclose(score, old[column], atol=1e-12, rtol=0)
    pd.concat(index_rows).to_csv(HERE / "inner_index.csv", index=False)
    pd.concat(provenance).to_csv(HERE / "provenance.csv", index=False)
    np.savez_compressed(HERE / "inner_predictions.npz", predictions=predictions, truth=truth,
                        cells=CELLS, modes=MODES, seeds=list(SEEDS))
    print(f"Reproduced all 360 original inner scores. Elapsed {perf_counter() - started:.1f}s.",
          flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train(Path(sys.argv[1]))
