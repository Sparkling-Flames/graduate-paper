"""Use the second kitchen's genuine templates on the first kitchen's exact four labels."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
sys.path.insert(0, str(REVIEW))
sys.path.insert(0, str(REVIEW.parent / "journal_discovery_20261202" / "action_objects"))
import reversal
from scarcity import schedule
from cmu.evaluate import SIGNS, GYROS, et_predict, proto_predict

SEEDS = (17, 29, 43)
ACC = [0, 1, 2, 6, 7, 8]


def training_sets(people, runs, sources):
    for seed in SEEDS:
        selected = schedule(people, runs, sources, seed)[:4].copy()
        selected[:2] += 1
        yield "original", str(seed), selected

    donors = sorted(set(people[sources]))
    assert len(donors) == 3
    for choice, group in enumerate(combinations(donors, 2), 1):
        first = [sources[people[sources] == p][0] for p in group]
        selected = np.array([first[0], first[0] + 1, first[1], first[1] + 1])
        yield "matched_people", str(choice), selected


def compact_templates(tx, labels, test):
    scale = tx.std(axis=(0, 1)).clip(min=1e-8)

    def direction(w):
        endpoints = w[:, -4:, ACC].mean(1) - w[:, :4, ACC].mean(1)
        return np.column_stack([endpoints / scale[ACC], w[:, :, GYROS].mean(1) / scale[GYROS]])

    train = direction(tx)
    centers = np.stack([train[labels == y].mean(0) for y in [0, 1]])
    return ((direction(test)[:, None] - centers) ** 2).sum(2).argmin(1)


def four_label_methods(tx, labels, test):
    flipped_time = tx[:, ::-1]
    preds = {"tree_real": et_predict(tx, labels, test)}
    for name, added, extra_labels in [
        ("tree_duplicate", tx, labels),
        ("tree_plain", flipped_time, 1 - labels),
        ("tree_sign", tx * SIGNS, 1 - labels),
        ("tree_physical", flipped_time * SIGNS, 1 - labels),
    ]:
        preds[name] = et_predict(np.concatenate([tx, added]), np.r_[labels, extra_labels], test)
    for kind in ["gyromean6", "mean12", "phase"]:
        preds["real_" + kind] = proto_predict(tx, labels, test, kind)
    preds["real_direction12"] = compact_templates(tx, labels, test)
    return preds


def fold(held, fixture, people, runs, fixtures, truth, waves):
    source = np.flatnonzero((people != held) & (fixtures == fixture) & (truth == 0))
    test = np.flatnonzero((people == held) & (fixtures == fixture))
    assert np.all(truth[source + 1] == 1)
    assert np.array_equal(runs[source], runs[source + 1])
    assert np.array_equal(fixtures[source], fixtures[source + 1])
    pred_rows, train_rows = [], []
    for design, allocation, idx in training_sets(people, runs, source):
        tx, labels = waves[idx], truth[idx]
        assert len(set(idx)) == 4 and labels.sum() == 2 and held not in people[idx]
        for i in idx:
            train_rows.append((design, allocation, held, fixture, int(i), people[i], runs[i], int(truth[i])))
        for name, pred in four_label_methods(tx, labels, waves[test]).items():
            pred_rows.extend((design, allocation, held, fixture, int(i), name, int(truth[i]), int(yhat))
                             for i, yhat in zip(test, pred))
    return pred_rows, train_rows


def evaluate(archive, jobs):
    with TemporaryDirectory() as tmp:
        # The published extractor also writes a coverage table. Keep the historical table intact.
        reversal.HERE = Path(tmp)
        people, runs, fixtures, truth, all_waves = map(np.array, zip(*reversal.extract(archive)))
    assert len(truth) == 802 and truth.sum() == 401
    waves = all_waves[:, :, :12]
    results = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(fold)(person, fixture, people, runs, fixtures, truth, waves)
        for person in sorted(set(people)) for fixture in sorted(set(fixtures)))
    df = pd.DataFrame([r for predictions, _ in results for r in predictions],
                      columns=["design", "allocation", "person", "fixture", "event_id", "method", "truth", "prediction"])
    train = pd.DataFrame([r for _, selections in results for r in selections],
                         columns=["design", "allocation", "held", "fixture", "event_id", "person", "run", "truth"])
    assert df.groupby(["design", "allocation", "method"]).event_id.nunique().eq(802).all()
    assert not df.duplicated(["design", "allocation", "method", "event_id"]).any()
    matched = train[train.design == "matched_people"].groupby(["held", "fixture", "allocation", "person"])
    assert matched.truth.size().eq(2).all() and matched.truth.sum().eq(1).all()
    df["correct"] = (df.truth == df.prediction).astype(int)
    train.to_csv(HERE / "kitchen_allocations.csv", index=False)
    df.to_csv(HERE / "kitchen_predictions.csv.gz", index=False)
    for name, keys in [("totals", ["design", "allocation", "method"]),
                       ("fixtures", ["design", "allocation", "fixture", "method"])]:
        counts = df.groupby(keys, as_index=False).agg(correct=("correct", "sum"), n=("truth", "size"))
        counts.to_csv(HERE / f"kitchen_{name}.csv", index=False)

    original = pd.read_csv(REVIEW / "kitchen" / "small_budget_predictions.csv.gz").query("budget == 4 and model == 'et'").copy()
    original["method"] = "tree_" + original.augmentation
    original["allocation"] = original.seed.astype(str)
    check = original.merge(df[df.design == "original"], on=["person", "fixture", "allocation", "event_id", "method"],
                           suffixes=("_published", "_rerun"), validate="one_to_one")
    assert len(check) == 802 * 3 * 3 and (check.truth_published == check.truth_rerun).all()
    print("Matched published tree predictions:", (check.prediction_published == check.prediction_rerun).sum(), "/", len(check))
    print(df.groupby(["design", "method", "allocation"]).correct.sum().unstack().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.archive, args.jobs)
