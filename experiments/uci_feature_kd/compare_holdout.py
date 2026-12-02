"""Compare the two UCI splits and independently score the saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent


def main(out):
    out = Path(out)
    new = pd.read_csv(out / "scores.csv")
    persons = pd.read_csv(out / "people.csv")
    activities = pd.read_csv(out / "classes.csv")
    labels = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
    with np.load(out / "predictions.npz") as z:
        y, who = z["labels"], z["people"]
        assert set(who) == {5, 11, 17, 23} and len(new) == 25
        for r in new.itertuples():
            pred = z[f"{r.method}_{r.seed}_{r.checkpoint}"]
            six = f1_score(y, pred, average=None, labels=range(6))
            np.testing.assert_allclose(100*six.mean(), r.pooled)
            mask = (activities.method == r.method) & (activities.seed == r.seed) & (activities.checkpoint == r.checkpoint)
            np.testing.assert_allclose(100*six, activities[mask].set_index("activity").loc[labels].f1)
            pp = persons[(persons.method == r.method) & (persons.seed == r.seed) & (persons.checkpoint == r.checkpoint)]
            for row in pp.itertuples():
                which = who == row.person
                assert which.sum() == row.windows
                np.testing.assert_allclose(100*f1_score(y[which],pred[which],average="macro",labels=range(6)), row.f1)
    old = pd.read_csv(HERE / "results/scores.csv")
    seeds = sorted(old.seed.unique())
    tables = []
    for tag, frame in [("original", old), ("new", new[new.method != "teacher"])]:
        for checkpoint in ("model", "last"):
            if tag == "original":
                column = "pooled" if checkpoint == "model" else "last_pooled"
                w = frame.pivot(index="seed",columns="method",values=column)
            else:
                w = frame[frame.checkpoint == checkpoint].pivot(index="seed",columns="method",values="pooled")
            assert list(w.index) == seeds and w.shape == (3,4) and not w.isna().any().any()
            w["feature_minus_output"] = w.feature - w.kd_ce
            w["feature_minus_ls"] = w.feature - w.ls
            tables.append(w.assign(split=tag,checkpoint=checkpoint).reset_index())
    paired = pd.concat(tables,ignore_index=True)
    paired.to_csv(out / "split_comparison.csv",index=False)
    print(paired.groupby(["split","checkpoint"]).mean().drop(columns="seed").round(3).to_string())
    print(paired[(paired.split=="new") & (paired.checkpoint=="model")].round(3).to_string(index=False))
    for field,frame in [("person",persons),("activity",activities)]:
        w = frame[frame.checkpoint=="model"].groupby([field,"method"]).f1.mean().unstack()
        w["feature_minus_output"] = w.feature-w.kd_ce
        w["feature_minus_ls"] = w.feature-w.ls
        w.to_csv(out / f"{field}_comparison.csv")
        print(w.round(2).to_string())
    print("Saved weights: train vs outer")
    print(new.groupby(["method","checkpoint"])[["train_f1","pooled","train_ce","outer_ce"]].mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "holdout_results")
    main(p.parse_args().out)
