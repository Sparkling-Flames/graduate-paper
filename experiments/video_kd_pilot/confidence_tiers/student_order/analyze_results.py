"""Compare the student-ordered assignment with its two frozen development controls."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
TIERS = HERE.parent
sys.path.insert(0, str(TIERS))
from analyze import MAPS, METRICS, SEEDS, UNIT, bootstrap_weights, score_model
from analyze_transfer import pair_credit, shared_decision_scores, summarize_draws


COMPARISONS = (("rank", "tier"), ("kd", "rank"), ("kd", "tier"))


def check_maps():
    dev = pd.read_csv(HERE / "development_clips.csv")
    rankers = pd.read_csv(HERE / "ranker_runs.csv").set_index("checkpoint")
    checks = []
    for fold in range(4):
        plan = pd.read_csv(HERE / "mappings" / f"fold{fold}.csv").set_index("clip")
        prior = pd.read_csv(TIERS / "mappings" / f"fold{fold}.csv").set_index("clip").loc[plan.index]
        assert set(plan.index) == set(dev.loc[dev.fold.ne(fold), "clip"])
        pd.testing.assert_frame_equal(plan[["label", "group", "clip_fold", "tier", "raw", "flip", "true_p_T2"]],
                                      prior[["label", "group", "clip_fold", "tier", "raw", "flip", "true_p_T2"]])
        for (inner, file), part in plan.groupby(["inner", "ranker"]):
            model = rankers.loc[file]
            assert {model.held_a, model.held_b} == {fold, inner}
            assert (HERE / file).is_file() and len(part) == len(dev[dev.fold.eq(inner)])
            fitted = dev[~dev.fold.isin([fold, inner])]
            assert (len(fitted), fitted.group.nunique()) == (model.train_clips, model.train_groups)
            assert set(fitted.group).isdisjoint(set(part.group) | set(dev[dev.fold.eq(fold)].group))
        ce_prob = expit((2 * plan.label.to_numpy() - 1)[:, None] * plan[["ce_raw", "ce_flip"]].to_numpy() / 2)
        np.testing.assert_allclose(ce_prob.mean(axis=1), plan.ce_true_p, rtol=0, atol=1e-12)
        percentiles = plan.groupby(["inner", "label"]).ce_true_p.rank(method="average", pct=True)
        np.testing.assert_allclose(plan.ce_percentile, percentiles, rtol=0, atol=1e-12)
        for (label, tier), cell in plan.groupby(["label", "tier"]):
            assert set(cell.donor_clip) == set(cell.index) and (cell.index != cell.donor_clip).all()
            actual = cell.true_p_T2.loc[cell.donor_clip].to_numpy()
            np.testing.assert_allclose(actual, cell.assigned_true_p_T2, rtol=0, atol=1e-12)
            own = cell.true_p_T2
            random_rhos = [own.corr(pd.Series(own.loc[prior.loc[cell.index, str(k)]].to_numpy(), index=cell.index),
                                    method="spearman") for k in MAPS]
            checks.append(dict(fold=fold, label=label, tier=tier, clips=len(cell),
                               self_before=int(cell.self_before_swap.sum()), self_after=0,
                               rho_random_with_own=np.mean(random_rhos),
                               rho_rank_with_own=own.corr(cell.assigned_true_p_T2, method="spearman"),
                               rho_rank_with_ce=cell.ce_percentile.corr(cell.assigned_true_p_T2, method="spearman")))
    pd.DataFrame(checks).to_csv(HERE / "mapping_checks.csv", index=False)


def transitions(data):
    p = data.pivot(index=UNIT, columns="method", values="p")
    label = p.index.get_level_values("label")
    hits = (p > 0.5).eq(label, axis=0)
    rows = []
    for current, reference in COMPARISONS:
        methods = [f"tier{k}" for k in MAPS] if reference == "tier" else [reference]
        for method in methods:
            a, b = hits[current], hits[method]
            for y in (0, 1):
                mask = label == y
                rows.append(dict(current=current, reference=reference, label=y, decisions=mask.sum(),
                                 corrected=(mask & a & ~b).sum(), introduced=(mask & ~a & b).sum()))
    changes = pd.DataFrame(rows).groupby(["current", "reference", "label"]).mean()
    changes["net_correct"] = changes.corrected - changes.introduced
    changes.to_csv(HERE / "class_changes.csv")


def main():
    check_maps()
    archived = pd.read_csv(TIERS / "predictions.csv.gz")
    old = archived[(archived.source == "rlvs_dev") & (archived.method.eq("kd") | archived.method.str.startswith("tier"))]
    new = pd.read_csv(HERE / "predictions.csv.gz")
    keys = ["fold", "clip", "group", "label"]
    identity = old[keys + ["teacher_p"]].drop_duplicates()
    new = new.merge(identity, on=keys, validate="many_to_one")
    assert len(identity) == 924 and len(new) == 2772
    data = pd.concat([old, new], ignore_index=True)
    assert data.groupby(UNIT).method.nunique().eq(5).all() and not data.duplicated(UNIT + ["method"]).any()
    assert np.isfinite(data[["margin", "p", "teacher_p"]]).all().all()
    groups, weights = bootstrap_weights("rlvs_dev", data, 2000)
    scores, draws = [], {family: [] for family in ("rank", "tier", "kd")}
    common, common_draws = [], []
    for fold, batch in data.groupby("fold"):
        for (seed, method), part in batch.groupby(["seed", "method"]):
            family = "tier" if method.startswith("tier") else method
            values, counts = score_model(part, groups, weights)
            # Revisit the previous analysis of opposite-label pairs using this new arm.
            y = part.label.to_numpy()
            teacher, student = part.teacher_p.to_numpy(), part.p.to_numpy()
            order = pair_credit(teacher[y == 1], teacher[y == 0])
            credit = pair_credit(student[y == 1], student[y == 0])
            np.testing.assert_allclose(credit.mean(), values[0, METRICS.index("auc")], atol=1e-12)
            pair_scores = {}
            for condition, mask in (("teacher_right", order == 1), ("teacher_reversed", order == 0)):
                pair_scores[condition + "_pairs"] = mask.sum()
                pair_scores["rate_when_" + condition] = credit[mask].mean() if mask.any() else np.nan
            scores.append(dict(fold=fold, seed=seed, method=method, family=family, clips=len(part),
                               **dict(zip(METRICS, values[0])), **counts, **pair_scores))
            draws[family].append(values)
        pairs, effects = shared_decision_scores(batch, groups, weights, comparisons=COMPARISONS)
        common.append(pairs.assign(fold=fold))
        common_draws.append(effects)
    models = pd.DataFrame(scores)
    ids = ["fold", "seed", "method"]
    baseline = pd.read_csv(TIERS / "analysis/model_scores.csv").query("source=='rlvs_dev'").set_index(ids)
    replayed = models.query("family!='rank'").set_index(ids)
    assert len(replayed) == 48 and set(models.seed) == set(SEEDS)
    np.testing.assert_allclose(replayed[METRICS], baseline.loc[replayed.index, METRICS], atol=1e-12, rtol=0)
    models.to_csv(HERE / "model_scores.csv", index=False)
    models.groupby("family")[[*METRICS, "rate_when_teacher_right", "rate_when_teacher_reversed"]].mean().to_csv(
        HERE / "method_means.csv")
    means = {family: np.mean(values, axis=0) for family, values in draws.items()}
    by_pair = models.groupby(["family", "fold", "seed"])[["auc", "f1_pp"]].mean()
    intervals, differences = [], []
    for current, reference in COMPARISONS:
        diff = means[current] - means[reference]
        for j, metric in enumerate(METRICS):
            intervals.append(dict(current=current, reference=reference, metric=metric, **summarize_draws(diff[:, j])))
        same = np.mean([entries[current, reference] for entries in common_draws], axis=0)
        intervals.append(dict(current=current, reference=reference, metric="common_failure_auc", **summarize_draws(same)))
        differences.append((by_pair.loc[current] - by_pair.loc[reference]).reset_index().assign(
            current=current, reference=reference))
    pd.DataFrame(intervals).to_csv(HERE / "paired_intervals.csv", index=False)
    pd.concat(differences).to_csv(HERE / "fold_seed_differences.csv", index=False)
    pd.concat(common).to_csv(HERE / "shared_decisions.csv", index=False)
    transitions(data)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
