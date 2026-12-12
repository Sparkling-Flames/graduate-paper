"""Paired grouped-development comparisons for the leave-one-out mean arm."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import MAPS, SEEDS, METRICS, UNIT, bootstrap_weights, score_model


def main():
    old = pd.read_csv(HERE.parent / "predictions.csv.gz")
    tiers = [f"tier{m}" for m in MAPS]
    old = old[old.source.eq("rlvs_dev") & old.method.isin(["kd", *tiers])]
    teacher = old[["clip", "label", "group", "fold", "teacher_p"]].drop_duplicates()
    new = pd.read_csv(HERE / "predictions.csv.gz").merge(teacher, validate="many_to_one", how="left")
    data = pd.concat([old, new], ignore_index=True)
    assert set(data.seed) == set(SEEDS) and len(teacher) == 924
    p = data.pivot(index=UNIT, columns="method", values="p")
    assert p.shape == (2772, 5) and not p.isna().any().any() and data.teacher_p.notna().all()
    hits = (p > .5).eq(p.index.get_level_values("label"), axis=0)
    groups, weights = bootstrap_weights("rlvs_dev", data, 2000)
    samples = {key: [] for key in ("kd", "mean", "tier")}
    rows = []
    for (fold, seed, method), part in data.groupby(["fold", "seed", "method"]):
        values, counts = score_model(part, groups, weights)
        np.testing.assert_allclose(values[0, :2], [100 * f1_score(part.label, part.p > .5, average="macro"),
                                                   roc_auc_score(part.label, part.p)], atol=1e-12, rtol=0)
        family = "tier" if method in tiers else method
        rows.append(dict(fold=fold, seed=seed, method=method, family=family, **dict(zip(METRICS, values[0])), **counts))
        samples[family].append(values)
    models = pd.DataFrame(rows)
    models.to_csv(HERE / "model_scores.csv", index=False)
    baseline = pd.read_csv(HERE.parent / "analysis/model_scores.csv").query("source=='rlvs_dev'")
    keys = ["fold", "seed", "method"]
    replay = models.query("family!='mean'").set_index(keys)
    np.testing.assert_allclose(replay[METRICS], baseline.set_index(keys).loc[replay.index, METRICS], atol=1e-12, rtol=0)
    means = {k: np.mean(v, axis=0) for k, v in samples.items()}
    models.groupby("family")[METRICS].mean().to_csv(HERE / "means.csv")
    paired = models.groupby(["family", "fold", "seed"])[METRICS].mean()
    intervals, diffs, changes = [], [], []
    for a, b in (("mean", "tier"), ("kd", "mean"), ("kd", "tier")):
        delta = means[a] - means[b]
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(delta[1:, j], [.025, .975])
            intervals.append(dict(current=a, reference=b, metric=metric, delta=delta[0, j],
                                  lo=lo, hi=hi, valid=len(delta)-1))
        diffs.append((paired.loc[a] - paired.loc[b]).reset_index().assign(current=a, reference=b))
        for other in tiers if b == "tier" else [b]:
            for label, part in hits.groupby(level="label"):
                changes.append(dict(current=a, reference=other, label=label, decisions=len(part),
                                    corrected=(part[a] & ~part[other]).sum(), introduced=(~part[a] & part[other]).sum()))
    pd.DataFrame(intervals).to_csv(HERE / "intervals.csv", index=False)
    pd.concat(diffs).to_csv(HERE / "fold_seed_differences.csv", index=False)
    pd.DataFrame(changes).to_csv(HERE / "class_changes.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
