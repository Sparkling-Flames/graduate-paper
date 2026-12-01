"""Can the two labeled people themselves choose between the two fixed methods?"""
import argparse
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from kitchen import HERE, REVIEW, SIGNS, et_predict, proto_predict, reversal
from cmu import evaluate

METHODS = ["real_gyromean6", "tree_physical"]
DONORS = ["donor_one", "donor_two"]


def donor_scores(fixture, donors, waves, truth):
    """Validate on the other labeled person, without reading any test event."""
    ordered = sorted(donors)
    scores = {}
    for a in ordered:
        train = donors[a]
        assert truth[train].tolist() == [0, 1]
        others = [b for b in ordered if b != a]
        valid = np.concatenate([donors[b] for b in others])
        x, y = waves[train], truth[train]
        proto = proto_predict(x, y, waves[valid], "gyromean6")
        tree = et_predict(np.r_[x, x[:, ::-1] * SIGNS], np.r_[y, 1 - y], waves[valid])
        correct = np.column_stack([proto == truth[valid], tree == truth[valid]]).reshape(len(others), 2, 2)
        for b, hits in zip(others, correct.sum(axis=1)):
            scores[a, b] = hits
    rows = []
    for a, b in combinations(ordered, 2):
        proto, tree = scores[a, b] + scores[b, a]
        rows.append((fixture, a, b, int(proto), int(tree)))
    return pd.DataFrame(rows, columns=["fixture", *DONORS, "proto_calibration_hits", "tree_calibration_hits"])


def opportunity(archive):
    with TemporaryDirectory() as tmp:
        reversal.HERE = Path(tmp)
        people, _, fixtures, truth, waves = map(np.array, zip(*reversal.extract(archive)))
    choices, train_map = [], []
    train = pd.read_csv(HERE / "kitchen_allocations.csv").query("design=='matched_people'")
    for fixture, group in train.groupby("fixture"):
        unique = group.drop_duplicates(["person", "event_id"]).sort_values(["person", "truth"])
        donors = {p: s.event_id.to_numpy() for p, s in unique.groupby("person")}
        assert all(len(ids) == 2 and np.all(people[ids] == p) and np.all(fixtures[ids] == fixture)
                   for p, ids in donors.items())
        choices.append(donor_scores(fixture, donors, waves[:, :, :12], truth))
        for (held, allocation), fold in group.groupby(["held", "allocation"]):
            a, b = sorted(fold.person.unique())
            train_map.append((held, fixture, allocation, a, b))
    by_fold = pd.DataFrame(train_map, columns=["person", "fixture", "allocation", *DONORS])
    test = pd.read_csv(HERE / "kitchen_predictions.csv.gz").query("design=='matched_people'")
    test = test.merge(by_fold, on=["person", "fixture", "allocation"], validate="many_to_one")
    return pd.concat(choices), test


def cmu(cache):
    with TemporaryDirectory() as tmp:
        evaluate.HERE = Path(tmp)
        copyfile(REVIEW / "cmu" / "video_header_check.json", evaluate.HERE / "video_header_check.json")
        meta, waves = evaluate.extract(cache)
    choices = []
    for fixture, group in meta.groupby("pair"):
        group = group.sort_values(["person", "truth", "annotation_start"]).drop_duplicates(["person", "truth"])
        donors = {p: s.index.to_numpy() for p, s in group.groupby("person") if len(s) == 2}
        choices.append(donor_scores(fixture, donors, waves[0.], meta.truth.to_numpy()))
    return pd.concat(choices), pd.read_csv(HERE / "cmu_all_pairs_predictions.csv.gz")


def summarize(corpus, choices, test):
    test = test[test.method.isin(METHODS)]
    assert (test.person != test.donor_one).all() and (test.person != test.donor_two).all()
    keys = ["fixture", *DONORS, "person", "event_id"]
    # There is exactly one prediction from each fixed four-label model per donor pair and test event.
    scores = test.pivot(index=keys, columns="method", values="correct").reset_index()
    scored = scores.merge(choices, on=["fixture", *DONORS], validate="many_to_one")
    assert len(scored) == len(scores) and scored[METHODS].notna().all().all()
    is_tree = scored.tree_calibration_hits > scored.proto_calibration_hits
    tie = scored.tree_calibration_hits == scored.proto_calibration_hits
    scored["choose_tie_proto"] = np.where(is_tree, scored.tree_physical, scored.real_gyromean6)
    scored["choose_tie_tree"] = np.where(is_tree | tie, scored.tree_physical, scored.real_gyromean6)
    rates = [*METHODS, "choose_tie_proto", "choose_tie_tree"]
    per_event = scored.groupby(["fixture", "event_id"], as_index=False)[rates].mean()
    summary = per_event.groupby("fixture")[rates].mean()
    summary["real_events"] = per_event.groupby("fixture").size()
    wins = np.sign(choices.tree_calibration_hits - choices.proto_calibration_hits)
    choices = choices.assign(choice=wins.map({0: "tie", 1: "tree", -1: "prototype"}))
    return summary.reset_index().assign(corpus=corpus), choices.assign(corpus=corpus)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("opportunity_zip", type=Path)
    p.add_argument("cmu_cache", type=Path)
    a = p.parse_args()
    results = [summarize("OPPORTUNITY", *opportunity(a.opportunity_zip)), summarize("CMU-MMAC", *cmu(a.cmu_cache))]
    summary = pd.concat([r[0] for r in results], ignore_index=True)
    summary.to_csv(HERE / "selection_results.csv", index=False)
    pd.concat([r[1] for r in results]).to_csv(HERE / "selection_calibration.csv", index=False)
    print(summary.to_string(index=False))
