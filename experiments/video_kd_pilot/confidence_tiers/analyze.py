"""Score fixed-budget students and compare three assignments of the same teacher scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "temperature_review"))
from external_intervals import metrics as rank_f1_auc


MAPS = (11231, 11232, 11233)
SEEDS = (20261121, 20261122, 20261123)
METHODS = {"ce": "ce", "kd": "kd"}
METHODS.update({f"{family}{m}": family for family in ("shuffle", "tier") for m in MAPS})
CONTRASTS = (("tier", "shuffle"), ("kd", "tier"), ("kd", "shuffle"))
METRICS = ["f1_pp", "auc", "nll", "accuracy", "recall0", "recall1", "teacher_rho"]
UNIT = ["fold", "seed", "clip", "group", "label"]
SUPPORT = {"rlvs_dev": (924, 80), "rlvs_internal": (209, 19), "owf": (563, 41), "hockey": (157, 15)}


def bootstrap_weights(source, rows, n_draws, seed=1121210):
    clips = rows[["fold", "clip", "group", "label"]].drop_duplicates()
    unique = clips.drop_duplicates("clip")
    assert (len(unique), unique.group.nunique()) == SUPPORT[source]
    assert len(clips[["clip", "group", "label"]].drop_duplicates()) == len(unique)
    if source == "rlvs_dev":
        assert len(clips) == len(unique) and clips.groupby("group").fold.nunique().max() == 1
        strata = [part for _, part in clips.groupby("fold")]
    else:
        assert clips.groupby("clip").fold.nunique().eq(4).all()
        strata = [unique]
    groups = pd.Index(sorted(unique.group.unique()))
    draws = np.zeros((n_draws, len(groups)), dtype=np.int32)
    valid = np.ones(n_draws, dtype=bool)
    rng = np.random.default_rng(seed)
    for part in strata:
        numbers, group_ix = np.unique(part.group, return_inverse=True)
        weights = rng.multinomial(len(numbers), np.full(len(numbers), 1 / len(numbers)), n_draws)
        draws[:, groups.get_indexer(numbers)] = weights
        for label in (0, 1):
            counts = np.bincount(group_ix[part.label == label], minlength=len(numbers))
            valid &= weights @ counts > 0
    # Row zero gives the unweighted point estimate; the same draws apply to all models.
    return groups, np.vstack([np.ones(len(groups), dtype=np.int32), draws[valid]])


def score_model(rows, groups, weights):
    ix = groups.get_indexer(rows.group)
    assert (ix >= 0).all()
    y = rows.label.to_numpy()
    pred = rows.p.to_numpy() > .5
    cells = np.bincount(4 * ix + 2 * y + pred, minlength=4 * len(groups)).reshape(-1, 4)
    tn, fp, fn, tp = (weights @ cells).T
    total = tn + fp + fn + tp
    losses = np.logaddexp(0, -(2 * y - 1) * rows.margin.to_numpy())
    loss_by_group = np.bincount(ix, weights=losses, minlength=len(groups))
    # Reuse the project's tied-rank implementation, including ranks inside every resample.
    ranked = rows.rename(columns={"teacher_p": "teacher"})
    parts = [rank_f1_auc(ranked, weights[start:start + 128, ix])
             for start in range(0, len(weights), 128)]
    rho, f1, auc = np.concatenate(parts).T
    scores = np.column_stack([f1, auc, (weights @ loss_by_group) / total,
                              (tn + tp) / total, tn / (tn + fp), tp / (tp + fn), rho])
    return scores, dict(tn=tn[0], fp=fp[0], fn=fn[0], tp=tp[0])


def score_source(source, data, n_draws):
    assert set(data.fold) == set(range(4)) and set(data.seed) == set(SEEDS)
    assert set(data.method) == set(METHODS) and set(data.label) == {0, 1}
    assert data.p.between(0, 1).all() and data.teacher_p.between(0, 1).all()
    assert np.isfinite(data.margin).all()
    support = data.groupby(["fold", "clip"])[["group", "label", "teacher_p"]].nunique()
    assert (support == 1).all().all()
    assert not data.duplicated(["fold", "seed", "clip", "method"]).any()
    assert data.groupby(["fold", "clip"]).size().eq(len(SEEDS) * len(METHODS)).all()
    groups, weights = bootstrap_weights(source, data, n_draws)
    per_model, draws = [], {family: [] for family in set(METHODS.values())}
    for (fold, seed, method), rows in data.groupby(["fold", "seed", "method"]):
        family = METHODS[method]
        values, counts = score_model(rows, groups, weights)
        mapping = int(method[len(family):]) if method != family else None
        per_model.append(dict(source=source, fold=fold, seed=seed, method=method, family=family,
                              mapping=mapping, n_clips=len(rows), n_groups=rows.group.nunique(),
                              **dict(zip(METRICS, values[0])), **counts))
        draws[family].append(values)
    means = {family: np.mean(values, axis=0) for family, values in draws.items()}
    intervals = []
    class_differences = {}
    for current, reference in CONTRASTS:
        delta = means[current] - means[reference]
        class_differences[f"{current}-{reference}"] = 100 * (
            delta[:, METRICS.index("recall0")] - delta[:, METRICS.index("recall1")])
        for j, metric in enumerate(METRICS):
            valid = delta[1:, j]
            valid = valid[np.isfinite(valid)]
            low, high = np.quantile(valid, [.025, .975])
            intervals.append(dict(source=source, current=current, reference=reference,
                                  metric=metric, delta=delta[0, j], lo=low, hi=high,
                                  attempted=n_draws, n_valid=len(valid)))
    class_differences["(tier-shuffle)-(kd-tier)"] = class_differences["tier-shuffle"] - class_differences["kd-tier"]
    interaction = []
    for comparison, values in class_differences.items():
        low, high = np.quantile(values[1:], [.025, .975])
        interaction.append(dict(source=source, analysis_type="posthoc", comparison=comparison,
                                metric="delta_recall0_minus_delta_recall1_pp", delta_pp=values[0],
                                lo_pp=low, hi_pp=high, attempted=n_draws, n_valid=len(values)-1))
    return pd.DataFrame(per_model), pd.DataFrame(intervals), pd.DataFrame(interaction)


def mapped(family, mapping):
    return family if family in ("ce", "kd") else f"{family}{mapping}"


def error_tables(data):
    probabilities = data.pivot(index=UNIT, columns="method", values="p")
    assert probabilities.notna().all().all()
    context = data[data.method == "ce"].set_index(UNIT).loc[probabilities.index]
    label = probabilities.index.get_level_values("label").to_numpy()
    hits = (probabilities > .5).eq(label, axis="index")
    clips = hits.index.to_frame(index=False)
    clips["eval_tier"] = context.eval_tier.to_numpy()
    clips["teacher_correct"] = (context.teacher_p.to_numpy() > .5) == label
    clips["ce_correct"] = hits.ce.to_numpy()
    for family in ("ce", "kd", "shuffle", "tier"):
        members = [name for name in METHODS if METHODS[name] == family]
        clips[family] = hits[members].mean(axis=1).to_numpy()

    def opportunities(keys, frame):
        aggregate = frame.groupby(keys).agg(
            unique_clips=("clip", "nunique"), decisions=("clip", "size"),
            **{family: (family, "sum") for family in ("ce", "kd", "shuffle", "tier")})
        long = aggregate.reset_index().melt(id_vars=[*keys, "unique_clips", "decisions"],
                                            var_name="family", value_name="student_correct")
        long["rate"] = long.student_correct / long.decisions
        return long

    by_ce = opportunities(["label", "ce_correct"], clips).assign(teacher_correct="all")
    by_both = opportunities(["label", "ce_correct", "teacher_correct"], clips)
    by_both["teacher_correct"] = by_both.teacher_correct.map({True: "yes", False: "no"})
    opportunity = pd.concat([by_ce, by_both], ignore_index=True)
    by_tier = opportunities(["label", "eval_tier"], clips.dropna(subset="eval_tier"))

    transition_rows = []
    for mapping in MAPS:
        for current, reference in CONTRASTS:
            a, b = hits[mapped(current, mapping)], hits[mapped(reference, mapping)]
            changes = pd.DataFrame({"corrected": a & ~b, "introduced": ~a & b})
            totals = changes.groupby(["fold", "seed", "label"]).agg(
                decisions=("corrected", "size"), corrected=("corrected", "sum"),
                introduced=("introduced", "sum")).reset_index()
            totals["net"] = totals.corrected - totals.introduced
            transition_rows.append(totals.assign(current=current, reference=reference, mapping=mapping))
    transitions = pd.concat(transition_rows, ignore_index=True)
    return clips, opportunity, by_tier, transitions


def contrasts_from_rates(frame, keys):
    ids = keys + ["unique_clips", "decisions"]
    correct = frame.pivot(index=ids, columns="family", values="student_correct")
    rows = []
    for current, reference in CONTRASTS:
        result = (correct[current] - correct[reference]).rename("net_correct").reset_index()
        result["change_pp"] = 100 * result.net_correct / result.decisions
        rows.append(result.assign(current=current, reference=reference))
    return pd.concat(rows, ignore_index=True)


def model_contrasts(per_model):
    ids = ["source", "fold", "seed"]
    rows = []
    for mapping in MAPS:
        for current, reference in CONTRASTS:
            a = per_model[per_model.method == mapped(current, mapping)].set_index(ids)[METRICS]
            b = per_model[per_model.method == mapped(reference, mapping)].set_index(ids)[METRICS]
            rows.append((a - b).reset_index().assign(current=current, reference=reference, mapping=mapping))
    return pd.concat(rows, ignore_index=True)


def analyze(data, output, n_draws=2000):
    assert set(data.source) == set(SUPPORT)
    models, intervals, interactions, clips, opportunity, tier, transitions = [], [], [], [], [], [], []
    for source, part in data.groupby("source"):
        scores, uncertainty, interaction = score_source(source, part, n_draws)
        models.append(scores)
        intervals.append(uncertainty)
        interactions.append(interaction)
        if source.startswith("rlvs"):
            assert set(part.eval_tier) == {"low", "high"}
            assert part.groupby(["fold", "clip"]).eval_tier.nunique().eq(1).all()
        else:
            assert part.eval_tier.isna().all()
        for records, frame in zip((clips, opportunity, tier, transitions), error_tables(part)):
            records.append(frame.assign(source=source))
    output.mkdir(parents=True, exist_ok=True)
    models, intervals, clips, opportunity, tier, transitions = [
        pd.concat(records, ignore_index=True) for records in (models, intervals, clips, opportunity, tier, transitions)]
    models["mapping"] = models.mapping.astype("Int64")
    models.to_csv(output / "model_scores.csv", index=False)
    means = models.groupby(["source", "family"])[METRICS].mean()
    means.to_csv(output / "means.csv")
    intervals.to_csv(output / "intervals.csv", index=False)
    pd.concat(interactions, ignore_index=True).to_csv(output / "class_interaction.csv", index=False)
    model_contrasts(models).to_csv(output / "contrasts_by_fold_seed_map.csv", index=False)
    clips.to_csv(output / "paired_clips.csv.gz", index=False)
    opportunity.to_csv(output / "opportunities.csv", index=False)
    opp_changes = contrasts_from_rates(opportunity, ["source", "label", "ce_correct", "teacher_correct"])
    opp_changes.to_csv(output / "opportunity_contrasts.csv", index=False)
    tier.to_csv(output / "by_eval_tier.csv", index=False)
    contrasts_from_rates(tier, ["source", "label", "eval_tier"]).to_csv(output / "eval_tier_contrasts.csv", index=False)
    transitions.to_csv(output / "transitions_by_fold_seed_map.csv", index=False)
    ids = ["source", "current", "reference", "label"]
    counts = ["decisions", "corrected", "introduced", "net"]
    paired = transitions.groupby(ids + ["mapping"])[counts].sum().groupby(ids).mean()
    paired.to_csv(output / "paired_transitions.csv")
    expected = opp_changes[opp_changes.teacher_correct == "all"].groupby(ids).net_correct.sum()
    np.testing.assert_allclose(paired.net, expected.loc[paired.index], atol=1e-10)
    for row in intervals.itertuples():
        a = means.loc[(row.source, row.current), row.metric]
        b = means.loc[(row.source, row.reference), row.metric]
        np.testing.assert_allclose(row.delta, a - b, atol=1e-10)
    print(means.round(4))


if __name__ == "__main__":
    data = pd.read_csv(ROOT / "predictions.csv.gz", float_precision="round_trip")
    with threadpool_limits(limits=1):
        analyze(data, ROOT / "analysis")
