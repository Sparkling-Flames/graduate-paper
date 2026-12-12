"""Reviewer checks on the existing RLVS predictions. No training or threshold selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analyze import MAPS, bootstrap_weights
from analyze_transfer import group_pair_weights, pair_credit, summarize_draws, weighted_pair_counts


ROOT = Path(__file__).resolve().parent
FAMILIES = {"kd": ["kd"], "tier": [f"tier{k}" for k in MAPS],
            "shuffle": [f"shuffle{k}" for k in MAPS]}


def training_curves():
    archived = pd.read_csv(ROOT / "scored_weights.csv")
    chosen = archived[archived.method.eq("kd") | archived.method.str.startswith("tier")]
    paths = [(row.method, ROOT.parent / row.checkpoint) for row in chosen.itertuples()]
    newer = pd.read_csv(ROOT / "student_order/student_runs.csv")
    paths.extend(("rank", ROOT / "student_order" / path) for path in newer.checkpoint)
    assert len(paths) == len({path for _, path in paths}) == 60
    rows = []
    for method, path in paths:
        curve = pd.read_csv(path.with_name("curves.csv")).set_index("epoch")
        change = curve.loc[30] - curve.loc[15]
        rows.append(dict(family="tier" if method.startswith("tier") else method,
                         train_down_val_up=(change.train_nll < 0 and change.val_nll > 0)))
    return pd.DataFrame(rows).groupby("family").train_down_val_up.agg(["sum", "size"])


def fold_auc(rows, groups, weights, families):
    meta = rows[["clip", "group", "label", "width", "height", "teacher_p"]].drop_duplicates().set_index("clip")
    assert meta.index.is_unique and meta.notna().all().all()
    probabilities = rows.pivot(index="clip", columns=["method", "seed"], values="p").loc[meta.index]
    assert probabilities.notna().all().all()
    positive = meta.label.to_numpy() == 1
    negative = ~positive
    widths = meta.width.to_numpy()
    heights = meta.height.to_numpy()
    same = ((widths[positive, None] == widths[negative]) & (heights[positive, None] == heights[negative]))
    common_224 = same & ((widths[positive] == 224) & (heights[positive] == 224))[:, None]
    ids = groups.get_indexer(meta.group)
    slot, pair_weights = group_pair_weights(ids[positive], ids[negative], weights)
    teacher = meta.teacher_p.to_numpy()
    teacher_order = pair_credit(teacher[positive], teacher[negative])
    strata = {"all": np.ones_like(same), "same_resolution": same,
              "teacher_right": teacher_order == 1, "teacher_reversed": teacher_order == 0}
    denominators = {key: weighted_pair_counts(mask, slot, pair_weights) for key, mask in strata.items()}
    curves = {}
    for family, methods in families.items():
        wins = np.zeros(same.shape)
        columns = probabilities.columns[probabilities.columns.get_level_values("method").isin(methods)]
        assert len(columns) == 3 * len(methods)
        for column in columns:
            scores = probabilities[column].to_numpy()
            wins += pair_credit(scores[positive], scores[negative])
        wins /= len(columns)
        for key, mask in strata.items():
            total = denominators[key]
            numerator = weighted_pair_counts(wins * mask, slot, pair_weights)
            curves[key, family] = np.divide(numerator, total, out=np.full_like(numerator, np.nan), where=total > 0)
    return curves, dict(all_pairs=same.size, same_resolution=int(same.sum()), square_224=int(common_224.sum()))


def main():
    manifest = pd.read_csv(ROOT.parent / "grouped_v2/manifest.csv").query("dataset == 'rlvs_full'")
    candidate = manifest[manifest.split.isin(["train", "val"])]
    print("Candidate, quarantined and retained counts by label")
    print(pd.crosstab(candidate.label, np.where(candidate.fold == -2, "quarantined", "retained")))
    print("Unrefreshed epoch 15 to 30 training NLL down and validation NLL up")
    print(training_curves())
    geometry = manifest[["clip", "group", "label", "width", "height"]]
    assert geometry["clip"].is_unique
    old = pd.read_csv(ROOT / "predictions.csv.gz")
    newer = pd.read_csv(ROOT / "student_order/predictions.csv.gz").assign(source="rlvs_dev")
    keys = ["source", "fold", "clip", "group", "label"]
    newer = newer.merge(old[keys + ["teacher_p"]].drop_duplicates(), on=keys, validate="many_to_one")
    assert len(newer) == 924 * 3
    inputs = pd.concat([old[old.source.isin(["rlvs_dev", "rlvs_internal"])], newer], ignore_index=True)
    rows = inputs.merge(geometry, on=["clip", "group", "label"], validate="many_to_one")
    assert len(rows) == len(inputs)
    original = pd.read_csv(ROOT / "analysis/means.csv").set_index(["source", "family"])
    checks, supports = [], []
    for source, sample in rows.groupby("source"):
        families = FAMILIES | ({"rank": ["rank"]} if source == "rlvs_dev" else {})
        groups, weights = bootstrap_weights(source, sample, 2000)
        folds = []
        for fold, part in sample.groupby("fold"):
            values, n = fold_auc(part, groups, weights, families)
            folds.append(values)
            supports.append(dict(source=source, fold=fold, **n))
        pooled = {key: np.mean([fold[key] for fold in folds], axis=0) for key in folds[0]}
        for family in FAMILIES:
            np.testing.assert_allclose(pooled["all", family][0], original.loc[(source, family), "auc"], atol=1e-12)
        contrasts = [("tier", "shuffle"), ("kd", "tier"), ("kd", "shuffle")]
        if "rank" in families:
            contrasts.extend([("rank", "tier"), ("kd", "rank")])
        for subset in ("all", "same_resolution"):
            for current, reference in contrasts:
                delta = pooled[subset, current] - pooled[subset, reference]
                checks.append(dict(source=source, pairs=subset, contrast=f"{current}-{reference}",
                                   **summarize_draws(delta)))
        gain_reversed = pooled["teacher_reversed", "kd"] - pooled["teacher_reversed", "shuffle"]
        gain_right = pooled["teacher_right", "kd"] - pooled["teacher_right", "shuffle"]
        checks.append(dict(source=source, pairs="teacher_reversed-minus-right", contrast="kd-shuffle",
                           **summarize_draws(gain_reversed - gain_right)))
        if "rank" in families:
            # A linear contrast avoids dividing by a noisy bootstrap denominator.
            midpoint = (pooled["all", "kd"] + pooled["all", "tier"]) / 2
            checks.append(dict(source=source, pairs="all", contrast="rank-midpoint",
                               **summarize_draws(pooled["all", "rank"] - midpoint)))
    print(pd.DataFrame(supports).to_string(index=False))
    print(pd.DataFrame(checks).round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
