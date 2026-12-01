"""Change only the annotated cut of the same four-label fridge experiment."""
from itertools import combinations
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from kitchen import HERE, SIGNS, et_predict, proto_predict, reversal


def crop(event):
    t = event[:, 0]
    x = event[:, 6:]
    full = reversal.phase_bins(x, t)
    left, left_item, right, right_item = event[:, 2:6].T
    # The crop sees that the hand manipulates the fridge; the opening/closing distinction is hidden.
    mask = ((left_item == 320) & np.isin(left, [204, 206])) | ((right_item == 520) & np.isin(right, [404, 406]))
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)) == -1)
    if len(starts) == 0:
        return full, None, (t[-1] - t[0]) / 1000, np.nan
    k = np.argmax(ends - starts)
    a, b = starts[k], ends[k]
    core = reversal.phase_bins(x[a:b], t[a:b])
    return full, core, (t[-1] - t[0]) / 1000, (t[b - 1] - t[a]) / 1000


def load(archive):
    rows, waves, inventory = [], {"whole": [], "core": []}, []
    columns = np.array([1, 250, 246, 247, 248, 249, *reversal.ARMS, 229, 230, 231]) - 1
    with ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if "-ADL" in n and n.endswith(".dat")):
            run = Path(name).stem
            data = np.loadtxt(z.open(name), usecols=columns)
            labels = data[:, 1]
            edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
            events = [(a, b, int(labels[a] == 404520)) for a, b in zip(edges, edges[1:])
                      if labels[a] in (406520, 404520)]
            for op, cl in zip(events, events[1:]):
                if (op[2], cl[2]) != (0, 1):
                    continue
                segments = [crop(data[a:b]) for a, b, _ in [op, cl]]
                full_ok = all(s[0] is not None for s in segments)
                both_ok = full_ok and all(s[1] is not None for s in segments)
                for (a, b, label), (full, core, sec_full, sec_core) in zip([op, cl], segments):
                    event_id = f"{run}_{a}"
                    inventory.append((event_id, run, label, full_ok, both_ok, sec_full, sec_core))
                    if both_ok:
                        rows.append((event_id, run[:2], label))
                        waves["whole"].append(full[:, :12])
                        waves["core"].append(core[:, :12])
    inventory = pd.DataFrame(inventory, columns=["event_id", "recording", "truth", "full_pair", "both_cuts_pair", "whole_seconds", "core_seconds"])
    assert inventory.full_pair.sum() == 256
    inventory.to_csv(HERE / "fridge_phase_events.csv", index=False)
    return pd.DataFrame(rows, columns=["event_id", "person", "truth"]), {k: np.stack(v) for k, v in waves.items()}


def compare(archive):
    events, representations = load(archive)
    truth = events.truth.to_numpy()
    rows = []
    for a, b in combinations(sorted(events.person.unique()), 2):
        train = np.r_[events.index[events.person == a][:2], events.index[events.person == b][:2]]
        test = np.flatnonzero(~events.person.isin([a, b]))
        labels = truth[train]
        assert np.array_equal(labels, [0, 1, 0, 1])
        for cut, x in representations.items():
            tx = x[train]
            pred = {
                "tree_physical": et_predict(np.r_[tx, tx[:, ::-1] * SIGNS], np.r_[labels, 1 - labels], x[test]),
                "real_gyromean6": proto_predict(tx, labels, x[test], "gyromean6"),
            }
            for method, yh in pred.items():
                for k, yp in zip(test, yh):
                    event = events.iloc[k]
                    rows.append((a, b, cut, method, event.person, event.event_id, int(truth[k]), int(yp)))
    df = pd.DataFrame(rows, columns=["donor_one", "donor_two", "cut", "method", "person", "event_id", "truth", "prediction"])
    df["correct"] = (df.truth == df.prediction).astype(int)
    df.to_csv(HERE / "fridge_phase_predictions.csv.gz", index=False)
    paired = df.pivot(index=["donor_one", "donor_two", "event_id", "method"], columns="cut", values="correct")
    assert paired.notna().all().all()
    out = df.groupby(["event_id", "cut", "method"]).correct.mean().groupby(["cut", "method"]).agg(["size", "mean"])
    out.to_csv(HERE / "fridge_phase_totals.csv")
    print(out.to_string())


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
