"""Paired analysis of the archived cloud students and the existing RLVS GPU controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import f1_score, roc_auc_score


HERE = Path(__file__).resolve().parent
CLOUD = HERE.parent
PILOT = CLOUD.parent
KEY = ["rule", "fold", "seed", "clip", "group", "label"]
KD = "C1_lambda0.5"
REGULARIZED = "C01_lambda05"


def training_trends(output):
    parts = []
    runs = pd.read_csv(CLOUD / "fit_analysis/all/run_provenance.csv")
    for run in runs.itertuples(index=False):
        folder = CLOUD.joinpath(*Path(run.folder).parts[-2:])
        curve = pd.read_csv(folder / "curves.csv")[["epoch", "ce"]]
        validation = pd.read_csv(folder / "development.csv")[["epoch", "val_nll", "val_f1"]]
        points = validation.merge(curve, on="epoch", validate="one_to_one").rename(columns={"ce": "train_batch_ce"})
        parts.append(points.assign(method=run.method, fold=run.fold, seed=run.seed))
    trends = pd.concat(parts, ignore_index=True)
    assert len(trends) == 24 * 7 and not trends.isna().any().any()
    trends.to_csv(output / "training_trends.csv", index=False)


def compare_heads(data, output):
    keys = KEY + ["method"]
    assert not data.duplicated(keys).any()
    data = data.assign(nll=np.logaddexp(0, -(2 * data.label - 1) * (data.logit1 - data.logit0)))
    baseline = data[data.method.eq(KD)][KEY + ["p", "nll", "epoch"]]
    regularized = data[data.method.eq(REGULARIZED)][KEY + ["p", "nll", "epoch"]]
    clips = baseline.merge(regularized, on=KEY, suffixes=("_C1", "_C01"), validate="one_to_one")
    assert len(clips) == 924 * 2
    correct_old = clips.p_C1.gt(.5).eq(clips.label)
    correct_new = clips.p_C01.gt(.5).eq(clips.label)
    clips["outcome"] = np.select([correct_old & correct_new, ~correct_old & ~correct_new, correct_new],
                                 ["both_correct", "both_wrong", "corrected"], default="introduced")
    for suffix, correct in (("C1", correct_old), ("C01", correct_new)):
        p = clips[f"p_{suffix}"]
        clips[f"high_conf_error_{suffix}"] = ~correct & (np.maximum(p, 1 - p) >= .95)
    clips.to_csv(output / "head_paired_clips.csv.gz", index=False)
    groups = clips.groupby(["rule", "outcome"]).agg(
        clips=("clip", "size"), nonviolent=("label", lambda y: y.eq(0).sum()),
        violent=("label", "sum"), mean_nll_C1=("nll_C1", "mean"), mean_nll_C01=("nll_C01", "mean"),
        high_conf_errors_C1=("high_conf_error_C1", "sum"), high_conf_errors_C01=("high_conf_error_C01", "sum"))
    groups.to_csv(output / "head_error_breakdown.csv")

    # Same epoch in both arms, independent of which epoch eventually won selection.
    scores = pd.read_csv(CLOUD / "fit_analysis/all/all_checkpoint_metrics.csv")
    losses = scores.pivot(index="epoch", columns=["method", "fold"], values="nll")
    delta = (losses[REGULARIZED] - losses[KD]).add_prefix("fold_")
    assert delta.shape == (7, 4)
    delta["mean_delta_nll"] = delta.mean(axis=1)
    delta.to_csv(output / "head_nll_by_epoch.csv")


def compare_ce(data, gpu, output):
    students = data.loc[data.method.ne("CE"), KEY + ["method", "p", "teacher_margin"]]
    ce = data.loc[data.method.eq("CE"), KEY + ["p"]].rename(columns={"p": "ce"})
    cloud = students.merge(ce, on=KEY, validate="many_to_one").assign(source="cloud_CPU")
    gpu = gpu.rename(columns={"teacher": "teacher_margin"}).assign(source="local_GPU", method=KD)
    pairs = pd.concat([cloud, gpu], ignore_index=True)
    effects, opportunities = [], []
    for (source, rule, seed, method), cohort in pairs.groupby(["source", "rule", "seed", "method"]):
        assert len(cohort) == cohort["clip"].nunique() == 924
        result = dict(source=source, rule=rule, seed=seed, method=method)
        for fold, g in cohort.groupby("fold"):
            good_ce, good_kd = g.ce.gt(.5).eq(g.label), g.p.gt(.5).eq(g.label)
            student_f1 = f1_score(g.label, g.p > .5, average="macro")
            ce_f1 = f1_score(g.label, g.ce > .5, average="macro")
            effects.append(dict(**result, fold=fold, corrected=(~good_ce & good_kd).sum(),
                                introduced=(good_ce & ~good_kd).sum(), f1_delta_pp=100 * (student_f1 - ce_f1),
                                auc_delta=roc_auc_score(g.label, g.p) - roc_auc_score(g.label, g.ce)))
        conf = np.maximum(cohort.ce, 1 - cohort.ce)
        ce_errors = cohort.ce.gt(.5).ne(cohort.label)
        teacher_correct = cohort.teacher_margin.gt(0).eq(cohort.label)
        for correct in (False, True):
            for lo, hi in ((.5, .75), (.75, .95), (.95, np.inf)):
                group = cohort[ce_errors & teacher_correct.eq(correct) & (conf >= lo) & (conf < hi)]
                opportunities.append(dict(**result, teacher_correct=correct, ce_confidence_from=lo,
                                          ce_errors=len(group), recovered=group.p.gt(.5).eq(group.label).sum()))
    pd.DataFrame(effects).to_csv(output / "student_vs_ce_by_fold.csv", index=False)
    pd.DataFrame(opportunities).to_csv(output / "ce_error_opportunities.csv", index=False)


def compare_targets(matched, output):
    dev = pd.read_csv(PILOT / "grouped_v2/manifest.csv").query("dataset=='rlvs_full' and fold>=0")
    members = pd.concat([dev.loc[dev.fold.ne(f), ["clip", "fold", "label"]]
                         .rename(columns={"fold": "clip_fold"}).assign(fold=f) for f in range(4)])
    inputs = {"rich_C1": PILOT / "pretrained_teacher/teacher_logits.csv.gz",
              "rich_C01": CLOUD / "head_targets/teacher_C0p1_training_logits.csv.gz"}
    if matched is not None:
        inputs["matched_C1"] = matched
    keys = ["clip", "clip_fold", "fold"]
    table = members.set_index(keys)
    records = []
    mean_margins = {}
    for name, path in inputs.items():
        targets = pd.read_csv(path).set_index(keys).loc[table.index]
        assert len(targets) == 2772 and targets.index.is_unique
        if "label" in targets:
            np.testing.assert_array_equal(targets.label, table.label)
        margin = targets[["raw", "flip"]].to_numpy()
        mean_margins[name] = targets[["raw", "flip"]].abs().mean(axis=1).groupby(level="fold").mean()
        table[name] = targets.raw
        # Compare raw-view ranks within each fold and true class, then give the eight cells equal weight.
        rank_correlations = [g[name].corr(g.rich_C1, method="spearman")
                             for _, g in table.groupby(["fold", "label"])]
        records.append(dict(target=name, training_views=margin.size, mean_abs_margin=np.abs(margin).mean(),
                            mean_max_probability_T2=expit(np.abs(margin) / 2).mean(),
                            mean_raw_within_class_rho_to_rich_C1=np.mean(rank_correlations)))
    pd.DataFrame(records).to_csv(output / "training_target_comparison.csv", index=False)
    return mean_margins["rich_C01"] / mean_margins["rich_C1"]


def compare_score_scale(data, gpu, fold_scales, output):
    # Estimate each positive factor using the two teachers' training margins only.
    # Apply it after inference; every within-fold rank and binary decision is preserved.
    assert (fold_scales > 0).all() and set(fold_scales.index) == set(range(4))
    cloud = data[data.method.isin(["CE", KD])].copy()
    cloud["margin"] = cloud.logit1 - cloud.logit0
    parts = [cloud.assign(source="cloud_CPU")]
    for col, name in (("p", KD), ("ce", "CE")):
        assert ((gpu[col] > 0) & (gpu[col] < 1)).all()
        parts.append(gpu.assign(source="local_GPU", method=name, margin=logit(gpu[col])))
    rows = []
    for (source, method, rule, seed, fold), g in pd.concat(parts).groupby(["source","method","rule","seed","fold"]):
        before = g.margin.to_numpy()
        after = before * fold_scales[fold]
        y = g.label.to_numpy()
        wrong = (before > 0) != y
        assert np.array_equal(before > 0, after > 0)
        assert roc_auc_score(y, before) == roc_auc_score(y, after)
        signed = 2 * y - 1
        rows.append(dict(source=source, method=method, rule=rule, seed=seed, fold=fold, clips=len(g),
                         scale=fold_scales[fold], errors=wrong.sum(),
                         nll_before=np.logaddexp(0, -signed * before).mean(),
                         nll_after=np.logaddexp(0, -signed * after).mean(),
                         high_errors_before=(wrong & (expit(np.abs(before)) >= .95)).sum(),
                         high_errors_after=(wrong & (expit(np.abs(after)) >= .95)).sum()))
    pd.DataFrame(rows).to_csv(output / "score_scale_by_fold.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--matched-targets", type=Path, help="Include margins from the local input-matching run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(CLOUD / "fit_analysis/all/analysis_predictions.csv.gz")
    gpu = pd.read_csv(PILOT / "temperature_review/development_predictions.csv.gz").query("T == 2")
    training_trends(args.output)
    compare_heads(data, args.output)
    compare_ce(data, gpu, args.output)
    fold_scales = compare_targets(args.matched_targets, args.output)
    compare_score_scale(data, gpu, fold_scales, args.output)
