"""Independent sklearn metric checks of the new archived predictions."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score



def metric(y, pred):
    return 100 * f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)


def run(out):
    OUT = out.resolve()
    with np.load(OUT / "orthogonal_predictions.npz") as f:
        y, p = f["truth"], f["predictions"]
    assert p.shape == (2, 3, 2, 2, 20, 528)
    cells = pd.read_csv(OUT / "cells.csv").set_index(["wifi_fields", "representation", "gps_anchor", "wifi_source"])
    checks = 0
    for w, m, a, c in np.ndindex(p.shape[:4]):
        index = (('prefix', 'six')[w], ('published', 'converted', 'rms')[m], ('same', 'other')[a], ('same', 'other')[c])
        value = np.mean([metric(y, z) for z in p[w, m, a, c]])
        np.testing.assert_allclose(cells.at[index, 'f1_pct'], value, rtol=0, atol=1e-10)
        checks += 1
    support = pd.read_csv(OUT / "target_support.csv")
    np.testing.assert_array_equal(support.label, y)
    assert (support.groupby("pair").size() == 2).all()
    assert (support.groupby("pair")[["session", "label"]].nunique() == 1).all().all()
    budget = pd.read_csv(OUT / "information_budget.csv")
    assert budget.train_rows.eq(1035).all()
    assert (budget.groupby("wifi_fields")[["onehot_columns", "input_columns", "max_features_sqrt"]].nunique() == 1).all().all()
    train = pd.read_csv(OUT / "training_labels.csv").pivot(index="label", columns="arm", values="train_rows")
    np.testing.assert_array_equal(train[0], train[1])
    assert train.sum().eq(1035).all()
    with np.load(OUT / "baseline_predictions.npz") as f:
        base_y, base_p = f["truth"], f["predictions"]
    np.testing.assert_array_equal(base_y, y)
    baseline = pd.read_csv(OUT / "baseline_replay.csv").set_index(["wifi", "representation", "exposure"])
    for w, m, a in np.ndindex(base_p.shape[:3]):
        index = (w, ('published', 'converted', 'rms')[m], ('same', 'other')[a])
        value = np.mean([metric(y, z) for z in base_p[w, m, a]])
        np.testing.assert_allclose(baseline.at[index, 'current_f1'], value, rtol=0, atol=1e-10)
    result = {"cells_checked_with_sklearn": checks, "baseline_cells_checked": 12,
              "targets": len(y), "all_support_and_fixed_budget_checks_passed": True}
    (OUT / "verification.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)
