"""Replay the second kitchen at a four-label budget over every eligible donor pair."""
import argparse
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from kitchen import HERE, REVIEW, four_label_methods
from cmu import evaluate


def predict_pair(meta, waves, fixture, donor_pair):
    eligible = meta[meta.pair == fixture]
    train = eligible[eligible.person.isin(donor_pair)].sort_values(["person", "truth", "annotation_start"])
    train = train.drop_duplicates(["person", "truth"])
    test = eligible[~eligible.person.isin(donor_pair)]
    assert train.truth.to_list() == [0, 1, 0, 1] and len(donor_pair) == 2
    pred = four_label_methods(waves[train.index], train.truth.to_numpy(), waves[test.index])
    rows = []
    for method, yhat in pred.items():
        for event, yp in zip(test.itertuples(), yhat):
            rows.append((fixture, *donor_pair, event.person, event.event_id, event.truth, method, int(yp)))
    return rows


def run(cache, jobs):
    original = REVIEW / "cmu"
    with TemporaryDirectory() as tmp:
        evaluate.HERE = Path(tmp)
        copyfile(original / "video_header_check.json", evaluate.HERE / "video_header_check.json")
        meta, waves = evaluate.extract(cache)
    frozen = pd.read_csv(original / "eval_events.csv").query("common_eligible").set_index("event_id")
    replay = meta.set_index("event_id").reindex(frozen.index)
    assert set(meta.event_id) == set(frozen.index) and len(meta) == 47
    for col in ["truth", "person", "pair", "full_start", "full_end"]:
        assert np.array_equal(replay[col], frozen[col])
    np.testing.assert_allclose(replay[["start_seconds", "end_seconds"]], frozen[["start_seconds", "end_seconds"]], rtol=0, atol=1e-8)

    tasks = []
    for fixture, group in meta.groupby("pair"):
        counts = group.groupby("person").truth.nunique()
        donors = sorted(counts[counts == 2].index)
        tasks.extend((fixture, pair) for pair in combinations(donors, 2))
    grouped = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(predict_pair)(meta, waves[0.], fixture, pair) for fixture, pair in tasks)
    df = pd.DataFrame([r for rows in grouped for r in rows],
                      columns=["fixture", "donor_one", "donor_two", "person", "event_id", "truth", "method", "prediction"])
    assert not df.duplicated(["donor_one", "donor_two", "event_id", "method"]).any()
    assert (df.person != df.donor_one).all() and (df.person != df.donor_two).all()
    df["correct"] = (df.truth == df.prediction).astype(int)
    df.to_csv(HERE / "cmu_all_pairs_predictions.csv.gz", index=False)
    event = df.groupby(["fixture", "event_id", "method"], as_index=False).correct.mean()
    summary = event.groupby(["fixture", "method"]).correct.agg(["mean", "size"]).rename(columns={"mean": "accuracy", "size": "real_events"})
    summary.to_csv(HERE / "cmu_all_pairs.csv")
    print(summary.to_string())

    budgets = pd.read_csv(original / "eval_four_label_budgets.csv").query("shift==0").copy()
    donor_pairs = budgets.chosen_people.str.split(";").map(sorted)
    budgets["donor_one"] = donor_pairs.str[0]
    budgets["donor_two"] = donor_pairs.str[1]
    prev = pd.read_csv(original / "eval_four_predictions.csv.gz").query("shift==0")
    prev = prev.merge(budgets, on=["pair", "held_person", "seed"], validate="many_to_one")
    prev = prev[prev.method != "linear_real"].copy()
    prev["method"] = prev.method.str.replace("prototype_real_", "real_", regex=False)
    joined = prev.merge(df, on=["donor_one", "donor_two", "event_id", "method"],
                        validate="many_to_one", suffixes=("_old", "_new"))
    assert len(joined) == len(prev)
    assert (joined.held_person == joined.person).all()
    assert (joined.truth_old == joined.truth_new).all()
    known_matches = (joined.prediction_old == joined.prediction_new)
    print("Matched published nominal predictions:", known_matches.sum(), "/", len(joined))
    if not known_matches.all():
        print(joined.assign(agree=known_matches).groupby("method").agree.agg(["sum", "size"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.cache, args.jobs)
