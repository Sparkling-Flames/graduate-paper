"""Locate gains in class ordering and measure how well students recognize their errors."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analyze import CONTRASTS, MAPS, METHODS, SEEDS, bootstrap_weights


ROOT = Path(__file__).resolve().parent
ORDERS = ("teacher_correct", "teacher_reversed", "teacher_tied")
COMPARISONS = (*CONTRASTS, ("kd", "ce"))


def student_metrics(labels, probabilities, margins):
    correct = (probabilities > 0.5) == labels
    confidence = np.abs(margins)
    accuracy = correct.mean()
    failure_auc = roc_auc_score(correct, confidence)
    augrc = (1 - failure_auc) * accuracy * (1 - accuracy) + (1 - accuracy) ** 2 / 2
    # Area under the empirical generalized-risk curve with linear interpolation at ties.
    ranks = rankdata(confidence)
    direct = ((~correct) * (ranks - 0.5)).sum() / len(labels) ** 2
    np.testing.assert_allclose(augrc, direct, atol=1e-12)
    return dict(accuracy=accuracy, failure_auc=failure_auc, augrc=augrc)


def group_pair_weights(first, second, weights):
    n_groups = weights.shape[1]
    pair_group = first[:, None] * n_groups + second
    cells, slot = np.unique(pair_group.ravel(), return_inverse=True)
    return slot, weights[:, cells // n_groups] * weights[:, cells % n_groups]


def weighted_pair_counts(values, slot, pair_weights):
    sums = np.bincount(slot, weights=values.ravel(), minlength=pair_weights.shape[1])
    return pair_weights @ sums


def pair_credit(a, b):
    return (a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b)


def shared_decision_scores(rows, groups, weights, comparisons=COMPARISONS):
    keys = ["seed", "clip", "label"]
    probabilities = rows.pivot(index=keys, columns="method", values="p")
    confidence = rows.pivot(index=keys, columns="method", values="margin").abs()
    clip_groups = rows[["clip", "group"]].drop_duplicates().set_index("clip").group
    records = []
    draws = {contrast: [] for contrast in comparisons}
    for seed, p in probabilities.groupby(level="seed"):
        correct = (p > 0.5).eq(p.index.get_level_values("label"), axis=0)
        for current, reference in comparisons:
            mappings = MAPS if reference in ("shuffle", "tier") else (None,)
            for mapping in mappings:
                left = f"{current}{mapping}" if current == "tier" else current
                right = f"{reference}{mapping}" if mapping is not None else reference
                shared = correct[left] == correct[right]
                truth = correct.loc[shared, left]
                scores = confidence.loc[truth.index]
                difference = roc_auc_score(truth, scores[left]) - roc_auc_score(truth, scores[right])
                ids = groups.get_indexer(clip_groups.loc[truth.index.get_level_values("clip")])
                good, bad = ids[truth], ids[~truth]
                slot, pair_weights = group_pair_weights(good, bad, weights)
                def credit(method):
                    values = scores[method].to_numpy()
                    return pair_credit(values[truth], values[~truth])
                numerator = weighted_pair_counts(credit(left) - credit(right), slot, pair_weights)
                denominator = ((weights @ np.bincount(good, minlength=len(groups)))
                               * (weights @ np.bincount(bad, minlength=len(groups))))
                draw = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
                np.testing.assert_allclose(draw[0], difference, atol=1e-12)
                draws[current, reference].append(draw)
                records.append(dict(seed=seed, current=current, reference=reference, mapping=mapping,
                                    common_correct=truth.sum(), common_wrong=(~truth).sum(),
                                    common_failure_auc_delta=difference))
    return pd.DataFrame(records), {key: np.mean(values, axis=0) for key, values in draws.items()}


def fold_results(rows, groups, weights):
    clips = rows[["clip", "label", "group", "teacher_p"]].drop_duplicates().set_index("clip")
    assert clips.index.is_unique
    labels = clips.label.to_numpy()
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    teacher = clips.teacher_p.to_numpy()
    difference = teacher[pos, None] - teacher[neg]
    masks = [difference > 0, difference < 0, difference == 0]
    group_index = groups.get_indexer(clips.group)
    assert (group_index >= 0).all()
    # A pair appears w_i * w_j times in a material-group resample.
    slot, pair_weights = group_pair_weights(group_index[pos], group_index[neg], weights)

    counts = np.column_stack([weighted_pair_counts(mask, slot, pair_weights) for mask in masks])
    total = counts.sum(axis=1)
    assert counts[0].sum() == len(pos) * len(neg)
    np.testing.assert_allclose((counts[0, 0] + counts[0, 2] / 2) / total[0],
                               roc_auc_score(labels, teacher))
    wins = {family: np.zeros(difference.shape) for family in set(METHODS.values())}
    n_models = {family: 0 for family in wins}
    metrics = []
    for (method, seed), model in rows.groupby(["method", "seed"]):
        part = model.set_index("clip").loc[clips.index]
        p = part.p.to_numpy()
        pair_wins = pair_credit(p[pos], p[neg])
        family = METHODS[method]
        wins[family] += pair_wins
        n_models[family] += 1
        metrics.append(dict(method=method, seed=seed, family=family, auc=pair_wins.mean(),
                            **student_metrics(labels, p, part.margin.to_numpy())))
    assert n_models == {"ce": len(SEEDS), "kd": len(SEEDS), "shuffle": 9, "tier": 9}
    # Average model-specific pair decisions, never ensemble the probabilities.
    rates = {family: [scores[mask].mean() / n_models[family] if mask.any() else np.nan for mask in masks]
             for family, scores in wins.items()}
    fold_draws, group_deltas = {}, {}
    for current, reference in COMPARISONS:
        change = wins[current] / n_models[current] - wins[reference] / n_models[reference]
        by_order = np.column_stack([weighted_pair_counts(change * mask, slot, pair_weights) for mask in masks])
        conditional = np.divide(by_order, counts, out=np.full_like(by_order, np.nan), where=counts > 0)
        contributions = by_order / total[:, None]
        delta = weighted_pair_counts(change, slot, pair_weights) / total
        np.testing.assert_allclose(contributions.sum(axis=1), delta, atol=1e-12)
        fold_draws[current, reference] = (conditional, contributions, delta)
        # Every clip is compared with all opposite-label clips in its own fold.
        # A mixed-label group receives the mean of its clips' concordance changes.
        per_clip = np.empty(len(labels))
        per_clip[pos], per_clip[neg] = change.mean(axis=1), change.mean(axis=0)
        grouped = pd.Series(per_clip, index=clips.group).groupby(level=0).mean()
        group_deltas[current, reference] = grouped
    return counts[0].astype(int), rates, fold_draws, group_deltas, pd.DataFrame(metrics)


def summarize_draws(draws):
    point = draws[0]
    valid = draws[1:][np.isfinite(draws[1:])]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return dict(delta=point, lo=lo, hi=hi, n_boot=len(valid))


def difficulty_within_tiers(predictions):
    ce = predictions.query("source == 'rlvs_dev' and method == 'ce'").copy()
    ce["student_true_margin"] = (2 * ce.label - 1) * ce.margin
    records = []
    for teacher_fold in range(4):
        target = pd.read_csv(ROOT / "mappings" / f"fold{teacher_fold}.csv")
        # Use the actual training teacher target and a CE score from a student
        # which held out that clip. Compare only clips scored by the same models.
        pairs = target.merge(ce, on=["clip", "label", "group"], validate="one_to_many")
        assert len(pairs) == len(target) * len(SEEDS)
        assert pairs.clip_fold.eq(pairs.fold).all() and pairs.fold.ne(teacher_fold).all()
        for (fold, seed, label, tier), part in pairs.groupby(["fold", "seed", "label", "tier"]):
            rho = part.true_p_T2.corr(part.student_true_margin, method="spearman")
            records.append(dict(teacher_fold=teacher_fold, ce_fold=fold, seed=seed, label=label,
                                tier=tier, clips=len(part), spearman=rho))
    return pd.DataFrame(records)


def main():
    predictions = pd.read_csv(ROOT / "predictions.csv.gz")
    pair_rows, fold_rows, material_rows, model_rows, shared_rows, shared_intervals = [], [], [], [], [], []
    for source, data in predictions.groupby("source"):
        groups, weights = bootstrap_weights(source, data, 2000)
        folds, shared_folds = [], []
        for fold, rows in data.groupby("fold"):
            counts, rates, draws, group_effects, models = fold_results(rows, groups, weights)
            folds.append(draws)
            model_rows.append(models.assign(source=source, fold=fold))
            shared, shared_draws = shared_decision_scores(rows, groups, weights)
            shared_folds.append(shared_draws)
            shared_rows.append(shared.assign(source=source, fold=fold))
            for (current, reference), (rate, contribution, delta) in draws.items():
                for i, order in enumerate(ORDERS):
                    fold_rows.append(dict(source=source, fold=fold, current=current, reference=reference,
                                          teacher_order=order, pairs=counts[i], total_pairs=counts.sum(),
                                          current_rate=rates[current][i], reference_rate=rates[reference][i],
                                          conditional_delta=rate[0, i], contribution=contribution[0, i],
                                          auc_delta=delta[0]))
                effect = group_effects[current, reference]
                material_rows.append(effect.rename("delta").reset_index().assign(
                    source=source, fold=fold, current=current, reference=reference))
        for current, reference in folds[0]:
            shared_delta = np.mean([fold[current, reference] for fold in shared_folds], axis=0)
            shared_intervals.append(dict(source=source, current=current, reference=reference,
                                         **summarize_draws(shared_delta)))
            # Equal weight for each fold, as in the main results. If a stratum is
            # absent in a resampled fold, that draw has no four-fold conditional rate.
            conditional, terms, total = [np.mean(arrays, axis=0) for arrays in zip(
                *(fold[current, reference] for fold in folds))]
            for i, order in enumerate(ORDERS):
                for name, series in (("conditional", conditional), ("contribution", terms)):
                    pair_rows.append(dict(source=source, current=current, reference=reference,
                                          teacher_order=order, metric=name, **summarize_draws(series[:, i])))
            pair_rows.append(dict(source=source, current=current, reference=reference, teacher_order="all",
                                  metric="auc", **summarize_draws(total)))

    models = pd.concat(model_rows, ignore_index=True)
    ids = ["source", "fold", "method", "seed"]
    original = pd.read_csv(ROOT / "analysis/model_scores.csv").set_index(ids)
    scored = models.set_index(ids)
    assert len(original) == len(scored) == 384 and original.index.is_unique and scored.index.is_unique
    np.testing.assert_allclose(scored.loc[original.index, ["accuracy", "auc"]],
                               original[["accuracy", "auc"]], atol=1e-12, rtol=0)
    directory = ROOT / "transfer"
    directory.mkdir(exist_ok=True)
    pd.DataFrame(pair_rows).to_csv(directory / "pair_contrasts.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(directory / "pair_folds.csv", index=False)
    material = pd.concat(material_rows, ignore_index=True)
    material.groupby(["source", "current", "reference", "group"]).delta.mean().to_csv(
        directory / "group_concordance.csv")
    models[ids + ["family", "accuracy", "failure_auc", "augrc"]].to_csv(
        directory / "failure_detection.csv", index=False)
    pd.concat(shared_rows, ignore_index=True).to_csv(directory / "shared_decisions.csv", index=False)
    pd.DataFrame(shared_intervals).to_csv(directory / "shared_intervals.csv", index=False)
    difficulty_within_tiers(predictions).to_csv(directory / "difficulty_within_tiers.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
