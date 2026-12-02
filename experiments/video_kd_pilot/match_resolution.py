"""Post-hoc RLVS test diagnostic. Balance exact source resolutions across classes."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

RESULTS = Path(__file__).resolve().parent / "results"
SIZE = ["width", "height"]


def main():
    manifest = pd.read_csv(RESULTS / "manifest.csv")
    test = manifest.query("dataset == 'rlvs' and split == 'test'")[["clip", "label", *SIZE]].copy()
    counts = test.groupby(SIZE + ["label"]).size().unstack(fill_value=0)
    strata = counts.rename(columns={0: "n0", 1: "n1"})
    strata["pairs"] = counts.min(axis=1)
    strata["support_clips"] = counts.sum(axis=1).where(strata.pairs > 0, 0)
    for label in (0, 1):
        strata[f"weight_{label}"] = strata.pairs.div(counts[label].replace(0, np.nan)).fillna(0)
    pairs = int(strata.pairs.sum())
    test = test.join(strata[["weight_0", "weight_1"]], on=SIZE, validate="many_to_one")
    test["weight"] = np.where(test.label.eq(0), test.weight_0, test.weight_1)
    mass = test.groupby(SIZE + ["label"]).weight.sum().unstack(fill_value=0)
    assert pairs > 0 and test["clip"].is_unique and len(test) == int(counts.to_numpy().sum())
    for label in (0, 1):
        np.testing.assert_allclose(mass[label], strata.pairs)
    support = int((test.weight > 0).sum())
    assert support == strata.support_clips.sum()

    predictions = pd.read_csv(RESULTS / "test_predictions.csv")
    own = predictions[(predictions.source == "rlvs") & (predictions.target == "rlvs") &
                      (predictions["view"] == "normal")]
    own = own[(own.checkpoint == "best") | ((own.method == "metadata") & (own.checkpoint == "fit"))]
    rows = []
    for (method, seed), g in own.groupby(["method", "seed"]):
        assert set(g["clip"]) == set(test["clip"])
        d = test.merge(g[["clip", "label", "prediction"]], on=["clip", "label"], validate="one_to_one")
        assert len(d) == len(test) and set(d.prediction) <= {0, 1}
        common = d[d.weight > 0].copy()
        raw = balanced_accuracy_score(d.label, d.prediction)
        restricted = balanced_accuracy_score(common.label, common.prediction)
        matched = balanced_accuracy_score(common.label, common.prediction, sample_weight=common.weight)
        common["correct"] = common.label.eq(common.prediction)
        recall = common.groupby(SIZE + ["label"]).correct.mean().unstack()
        check = recall.mean(axis=1).mul(strata.loc[recall.index, "pairs"]).sum() / pairs
        np.testing.assert_allclose(matched, check)
        rows.append(dict(method=method, seed=seed, all_ba_pct=100*raw,
                         support_ba_pct=100*restricted, resolution_matched_ba_pct=100*matched))
    frame = pd.DataFrame(rows)
    summary = frame.groupby("method").mean(numeric_only=True).drop(columns="seed")
    summary.insert(0, "n_models", frame.groupby("method").seed.size())
    assert summary.n_models.to_dict() == dict(ce=3, kd=3, ls=3, metadata=1, teacher=1)
    summary["matched_minus_all_pp"] = summary.resolution_matched_ba_pct - summary.all_ba_pct
    summary = summary.assign(test_clips=len(test), support_clips=support,
                             support_resolutions=int((strata.pairs > 0).sum()), matched_pairs=pairs)
    strata.to_csv(RESULTS / "resolution_strata.csv")
    summary.to_csv(RESULTS / "resolution_balance.csv")
    print(strata[strata.pairs > 0].to_string())
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
