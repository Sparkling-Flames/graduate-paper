"""Paired sensitivity to classifier seed, keeping extraction, cohort and splits fixed."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "classifier"))
from classify import load_private, split_sets


def run(cache):
    frame, inputs, _ = load_private(cache)
    plans = list(split_sets(frame))
    labels = sorted(frame.label.unique())
    results = []
    for seed in range(1, 21):
        model = ExtraTreesClassifier(n_estimators=8, criterion="entropy", class_weight="balanced",
                                     max_features="sqrt", random_state=seed)
        official = []
        other = []
        for split, train, test in plans:
            trials = []
            for method in ("native", "common_g"):
                x = inputs[method]
                fitted = clone(model).fit(x[train], frame.label.iloc[train])
                trials.append(fitted.predict(x[test]))
            rows = np.column_stack([frame.label.iloc[test], *trials])
            if split.startswith("official_fold_"):
                official.append(rows)
            else:
                other.append((split, rows))
        for split, rows in [*other, ("official_pooled", np.vstack(official))]:
            y, native, common = rows.T
            a, b = [(y == pred).mean() for pred in (native, common)]
            f, h = [f1_score(y, pred, labels=labels, average="macro", zero_division=0)
                    for pred in (native, common)]
            results.append(dict(seed=seed, split=split, n=len(y), native_acc=a, common_g_acc=b,
                                delta_acc=b-a, native_macro_f1=f, common_g_macro_f1=h,
                                delta_macro_f1=h-f))
    out = pd.DataFrame(results)
    out.to_csv(HERE / "seed_sensitivity.csv", index=False, float_format="%.8f")
    main = pd.read_csv(HERE / "classifier" / "metrics.csv").set_index(["split", "method"])
    for row in out[out.seed == 1].itertuples():
        for method in ("native", "common_g"):
            assert np.isclose(getattr(row, method+"_acc"), main.at[(row.split, method), "accuracy"])
            assert np.isclose(getattr(row, method+"_macro_f1"), main.at[(row.split, method), "macro_f1_15"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    run(p.parse_args().cache)
