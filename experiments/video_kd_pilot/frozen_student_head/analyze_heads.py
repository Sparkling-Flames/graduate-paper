"""Paired outer-fold analysis of frozen-backbone readouts; never selects a head.

Imports the archived scale-control metric/event/bootstrap implementation without
editing it. C1 is the declared primary backbone, the other sources are descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


SOURCES = ["CE", "C1", "scaled_C1", "C01"]
METHODS = ["original", "margin_affine", "linear32"]
SEEDS = [20261121, 20261122, 20261123]
COMPARISONS = [("linear32", "original"), ("margin_affine", "original"),
               ("linear32", "margin_affine")]
ID = ["clip", "index", "label", "group", "fold", "seed"]


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(source, method):
    return source + "|" + method


def helper_module(path):
    spec = importlib.util.spec_from_file_location("_frozen_head_metric_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.CONTRASTS = [(encode(source, method), encode(source, reference))
                        for source in SOURCES for method, reference in COMPARISONS]
    return module


def load_predictions(args, canonical):
    complete = read_json(args.heads / "completion.json")
    assert complete["complete"] and complete["fitted_backbones"] == 48 and complete["new_heads"] == 96
    frames, audits, artifacts = [], [], []
    for source in SOURCES:
        for fold in range(4):
            val = canonical[canonical.fold.eq(fold)].sort_values("clip").reset_index(drop=True)
            for seed in SEEDS:
                name = f"fold{fold}_{source}_seed{seed}"
                folder = args.heads / name
                done = read_json(folder / "done.json")
                identity = done["identity"]
                assert done["complete"] and done["model_parameters"] == 19258
                assert identity["condition"] == source and identity["fold"] == fold and identity["seed"] == seed
                assert identity["script_sha256"] == complete["script_sha256"]
                assert not any(identity[k] for k in ["validation_selection", "backbone_updated", "bn_refreshed", "heldout_or_external_read"])
                assert identity["lambda_grid"] == [1e-4, 1e-3, 1e-2, .1, 1.]
                assert identity["view_weight"] == .5 and not identity["class_balancing"]
                predictions = read_csv(folder / "predictions.csv.gz")
                assert set(predictions.method) == set(METHODS)
                assert predictions.condition.eq(source).all() and predictions.fold.eq(fold).all() and predictions.seed.eq(seed).all()
                assert np.isfinite(predictions[["margin", "p", "deployment_margin", "deployment_p"]]).all().all()
                assert np.allclose(predictions.p, expit(predictions.margin), atol=2e-15, rtol=2e-15)
                for method in METHODS:
                    g = predictions[predictions.method.eq(method)].sort_values("clip").reset_index(drop=True)
                    assert len(g) == len(val) and g["clip"].is_unique
                    pd.testing.assert_frame_equal(g[["clip", "index", "label", "group", "fold"]],
                                                  val[["clip", "index", "label", "group", "fold"]], check_dtype=False)
                base = predictions[predictions.method.eq("original")].set_index("clip", verify_integrity=True)
                affine = predictions[predictions.method.eq("margin_affine")].set_index("clip", verify_integrity=True).loc[base.index]
                meta = {row["method"]: row for row in done["heads"]}
                a, b = meta["margin_affine"]["raw_margin_slope"], meta["margin_affine"]["raw_margin_offset"]
                assert a > 0
                np.testing.assert_allclose(affine.margin, a * base.margin + b, atol=1e-12, rtol=1e-12)
                assert roc_auc_score(base.label, base.margin) == roc_auc_score(affine.label, affine.margin)
                archived = args.repo / "experiments/video_kd_pilot/teacher_scale_control/fits" / name / "validation_predictions.csv.gz"
                old = read_csv(archived).set_index("clip", verify_integrity=True).loc[base.index]
                logits = old[["logit0", "logit1"]].to_numpy(dtype=np.float32).astype(np.float64)
                old_margin = logits[:, 1] - logits[:, 0]
                np.testing.assert_allclose(base.margin, old_margin, atol=1e-12, rtol=1e-12)
                assert np.array_equal(base.margin.gt(0), old_margin > 0)
                assert roc_auc_score(base.label, base.margin) == roc_auc_score(old.label, old_margin)
                for method in ["margin_affine", "linear32"]:
                    assert meta[method]["success"]
                    assert meta[method]["projected_gradient_max_absolute"] <= meta[method]["kkt_tolerance"]
                audits.append(dict(source_condition=source, fold=fold, seed=seed,
                                   validation_clips=len(base), original_argmax_differences=0,
                                   original_max_abs_margin_difference=float(np.abs(base.margin.to_numpy()-old_margin).max()),
                                   affine_positive_slope=a, affine_offset=b, affine_auc_difference=0.,
                                   inner_assignment_signature=done["inner_assignment_signature"],
                                   linear32_lambda=meta["linear32"]["lambda_l2"],
                                   margin_affine_lambda=meta["margin_affine"]["lambda_l2"]))
                frames.append(predictions.rename(columns={"condition": "source_condition"}).assign(
                    condition=predictions.method.map(lambda m: encode(source, m))))
                for path in [folder/"predictions.csv.gz", folder/"done.json", archived]:
                    artifacts.append(dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size))
    audits = pd.DataFrame(audits)
    assert audits.groupby("fold").inner_assignment_signature.nunique().eq(1).all()
    predictions = pd.concat(frames, ignore_index=True)
    assert len(predictions) == 33264
    assert predictions.groupby(["source_condition", "method", "seed"]).size().eq(924).all()
    return predictions, audits, pd.DataFrame(artifacts)


def threshold_check(original, current):
    target = current > 0
    zero, one = original[~target], original[target]
    feasible = not len(zero) or not len(one) or float(zero.max()) < float(one.min())
    order = np.argsort(original, kind="stable")
    x, y = original[order], target[order]
    # Descriptive distance from the NEW decisions to any threshold on OLD scores.
    # No ground-truth label is used and no threshold is selected for evaluation.
    edges = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1, len(x)]
    cumulative_one = np.r_[0, np.cumsum(y)]
    cumulative_zero = np.r_[0, np.cumsum(~y)]
    mismatch = cumulative_one[edges] + cumulative_zero[-1] - cumulative_zero[edges]
    minimum = int(mismatch.min())
    assert feasible == (minimum == 0)
    return dict(reproducible_by_one_original_margin_threshold=bool(feasible),
                minimum_decision_disagreements_to_any_original_margin_threshold=minimum,
                max_original_margin_among_new_negatives=float(zero.max()) if len(zero) else np.nan,
                min_original_margin_among_new_positives=float(one.min()) if len(one) else np.nan)


def rank_and_threshold(predictions, output):
    rows = []
    for (source, fold, seed), g in predictions.groupby(["source_condition", "fold", "seed"]):
        old = g[g.method.eq("original")].set_index("clip", verify_integrity=True)
        for method in ["margin_affine", "linear32"]:
            new = g[g.method.eq(method)].set_index("clip", verify_integrity=True).loc[old.index]
            x, z = old.margin.to_numpy(), new.margin.to_numpy()
            row = dict(source_condition=source, method=method, fold=fold, seed=seed,
                       validation_clips=len(old), spearman_with_original=float(spearmanr(x, z).statistic),
                       original_auc=roc_auc_score(old.label, x), current_auc=roc_auc_score(new.label, z),
                       delta_auc=roc_auc_score(new.label, z)-roc_auc_score(old.label, x),
                       **threshold_check(x, z))
            if method == "margin_affine":
                assert row["reproducible_by_one_original_margin_threshold"] and row["delta_auc"] == 0
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output / "rank_and_threshold_by_fold_seed.csv", index=False)
    return result


def score_tables(predictions, helper, output):
    scores = pd.DataFrame([dict(source_condition=source, method=method, condition=encode(source,method),
                                seed=seed, fold=fold, **helper.metric_values(g))
                           for (source, method, seed, fold), g in predictions.groupby(["source_condition", "method", "seed", "fold"])])
    scores.to_csv(output/"metrics_by_fold_seed.csv", index=False)
    key = ["source_condition", "method", "seed"]
    seeds = scores.groupby(key)[helper.SCORE_METRICS].mean().join(scores.groupby(key)[helper.COUNT_METRICS].sum())
    seeds["high_conf_error_rate_given_high"] = seeds.high_conf_errors / seeds.high_conf_predictions.replace(0,np.nan)
    seeds.to_csv(output/"metrics_by_seed.csv")
    summary = seeds.groupby(["source_condition", "method"]).agg(["mean", "min", "max", "sum"])
    summary.columns = [f"{name}_{stat}" for name,stat in summary.columns]
    summary.to_csv(output/"metrics_seed_summary.csv")
    differences=[]
    for source in SOURCES:
        for method, reference in COMPARISONS:
            for seed in SEEDS:
                diff = seeds.loc[source,method,seed]-seeds.loc[source,reference,seed]
                differences.append(dict(source_condition=source, method=method, reference_method=reference, seed=seed,
                                        **{"delta_"+k:diff[k] for k in helper.SCORE_METRICS+helper.COUNT_METRICS}))
    differences=pd.DataFrame(differences)
    differences.to_csv(output/"differences_by_seed.csv",index=False)
    return scores,seeds,differences


def paired_tables(predictions, helper, output):
    frames=[]
    for source in SOURCES:
        for method, reference in COMPARISONS:
            a=predictions[predictions.source_condition.eq(source)&predictions.method.eq(method)]
            b=predictions[predictions.source_condition.eq(source)&predictions.method.eq(reference)][ID+["margin","p"]].rename(
                columns={"margin":"reference_margin","p":"reference_p"})
            g=a.merge(b,on=ID,validate="one_to_one").assign(reference_method=reference,reference=encode(source,reference))
            old_good=g.reference_margin.gt(0).eq(g.label);new_good=g.margin.gt(0).eq(g.label)
            g["outcome"]=np.select([old_good&new_good,~old_good&~new_good,~old_good&new_good],
                                    ["both_correct","both_wrong","corrected"],default="introduced")
            g["reference_nll"]=np.logaddexp(0,-(2*g.label-1)*g.reference_margin)
            g["current_nll"]=np.logaddexp(0,-(2*g.label-1)*g.margin)
            frames.append(g)
    pairs=pd.concat(frames,ignore_index=True)
    pairs.to_csv(output/"paired_clips.csv.gz",index=False)
    key=["source_condition","method","reference_method","seed"]
    by_seed=None
    for extra,name in [([],"seed"),(["fold"],"fold_seed"),(["fold","group"],"group_seed")]:
        rows=[]
        for index,g in pairs.groupby(key+extra):
            values=helper.events(g)
            assert values["net_correct"]==values["reference_errors"]-values["current_errors"]
            rows.append(dict(zip(key+extra,index))|values)
        frame=pd.DataFrame(rows);frame.to_csv(output/f"paired_events_by_{name}.csv",index=False)
        if not extra:by_seed=frame
    event_cols=[c for c in by_seed if c not in key]
    summary=by_seed.groupby(key[:3])[event_cols].agg(["mean","min","max","sum"])
    summary.columns=[f"{name}_{stat}" for name,stat in summary.columns]
    summary.to_csv(output/"paired_events_seed_summary.csv")
    consistency=pairs.groupby(key[:3]+["fold","clip","group","label"]).agg(
        seed_judgments=("seed","size"), corrected_seeds=("outcome",lambda x:x.eq("corrected").sum()),
        introduced_seeds=("outcome",lambda x:x.eq("introduced").sum()),
        both_wrong_seeds=("outcome",lambda x:x.eq("both_wrong").sum()))
    assert consistency.seed_judgments.eq(3).all()
    consistency.to_csv(output/"clip_seed_consistency.csv")
    return pairs,by_seed


def group_contributions(pairs,helper,output):
    """Count contributions; these are not additive contributions to macro-F1."""
    key=["source_condition","method","reference_method","fold","group"]
    rows=[]
    for index,g in pairs.groupby(key):
        rows.append(dict(zip(key,index))|dict(unique_clips=g["clip"].nunique(),
                    nonviolent_clips=g.loc[g.label.eq(0),"clip"].nunique(),
                    violent_clips=g.loc[g.label.eq(1),"clip"].nunique(),**helper.events(g)))
    grouped=pd.DataFrame(rows)
    grouped.to_csv(output/"paired_events_by_group_all_seeds.csv",index=False)
    c1=grouped[(grouped.source_condition=="C1")&(grouped.method=="linear32")&
               (grouped.reference_method=="original")].copy()
    c1.sort_values(["net_correct","corrected","group"],ascending=[False,False,True]).to_csv(
        output/"primary_group_contributions.csv",index=False)
    total_corrected=int(c1.corrected.sum());total_introduced=int(c1.introduced.sum())
    primary_pairs=pairs[(pairs.source_condition=="C1")&(pairs.method=="linear32")&
                        (pairs.reference_method=="original")]
    assert total_corrected==int(primary_pairs.outcome.eq("corrected").sum())
    assert total_introduced==int(primary_pairs.outcome.eq("introduced").sum())
    summary=dict(scope="C1 linear32 minus original; counts across three repeated seed judgments, not F1 attribution",
                 material_groups=80,groups_with_corrections=int(c1.corrected.gt(0).sum()),
                 groups_with_introduced_errors=int(c1.introduced.gt(0).sum()),
                 net_positive_groups=int(c1.net_correct.gt(0).sum()),
                 net_negative_groups=int(c1.net_correct.lt(0).sum()),net_zero_groups=int(c1.net_correct.eq(0).sum()),
                 corrected_judgments=total_corrected,introduced_judgments=total_introduced,
                 top_three_correction_groups_share=float(c1.corrected.nlargest(3).sum()/total_corrected),
                 top_three_introduction_groups_share=float(c1.introduced.nlargest(3).sum()/total_introduced),
                 top_gains=c1.nlargest(5,"net_correct").to_dict("records"),
                 top_losses=c1.nsmallest(5,"net_correct").to_dict("records"))
    (output/"primary_group_concentration.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    return grouped


def focus_subsets(predictions,pairs,helper,args):
    pilot=args.repo/"experiments/video_kd_pilot"
    path=pilot/"teacher_scale_control/analysis/nonviolent_review_candidates.csv"
    candidates=read_csv(path)
    focus=candidates[candidates.all_training_conditions_persistent_false_positive].copy()
    focus=focus[["clip","index","label","group","fold"]]
    assert len(focus)==49 and focus.label.eq(0).all() and focus.group.nunique()==16
    original=read_csv(pilot/"pretrained_teacher/teacher_logits.csv.gz")
    matched=read_csv(pilot/"matched_student/teacher_margins.csv.gz")
    for name,teacher in [("original",original),("matched8",matched)]:
        teacher=teacher[teacher.clip_fold.eq(teacher.fold)&teacher.fold.ge(0)]
        assert len(teacher)==924 and teacher["clip"].is_unique
        focus=focus.merge(teacher[["clip","fold","raw"]].rename(columns={"raw":name+"_teacher_margin"}),
                          on=["clip","fold"],validate="one_to_one")
        focus[name+"_teacher_correct"]=focus[name+"_teacher_margin"].le(0)
    focus["both_teachers_correct"]=focus.original_teacher_correct&focus.matched8_teacher_correct
    assert focus.original_teacher_correct.sum()==31 and focus.matched8_teacher_correct.sum()==25
    assert focus.both_teachers_correct.sum()==19
    manual_path=pilot/"teacher_scale_review/nonviolent_content.csv"
    if manual_path.exists():
        manual=read_csv(manual_path)
        assert set(manual["clip"])==set(focus["clip"])
        focus=focus.merge(manual[["clip","group","fold","category","visible_content","original_frames_checked"]],
                          on=["clip","group","fold"],validate="one_to_one")
    subsets={"all_49":set(focus["clip"]),
             "original_teacher_correct_31":set(focus.loc[focus.original_teacher_correct,"clip"]),
             "matched8_teacher_correct_25":set(focus.loc[focus.matched8_teacher_correct,"clip"]),
             "both_teachers_correct_19":set(focus.loc[focus.both_teachers_correct,"clip"])}
    if args.violin_clips:
        violin=set(args.violin_clips)
        assert len(violin)==7 and violin <= subsets["all_49"]
        assert focus.loc[focus["clip"].isin(violin),"group"].eq(30).all()
        assert focus.loc[focus["clip"].isin(violin),"both_teachers_correct"].all()
        focus["manual_violin_subset"]=focus["clip"].isin(violin)
        subsets["manual_violin_subset"]=violin
    focus.to_csv(args.output/"focus49_membership_and_teachers.csv",index=False)
    selected=predictions[predictions["clip"].isin(subsets["all_49"])].merge(
        focus.drop(columns=["index","label","group"]),on=["clip","fold"],validate="many_to_one")
    assert selected[selected.method.eq("original")].margin.gt(0).all()
    selected.to_csv(args.output/"focus49_predictions.csv.gz",index=False)
    recovery=selected.assign(correct=selected.margin.le(0)).groupby(["source_condition","method","clip","group","fold"]).agg(
        correct_seeds=("correct","sum"),seed_judgments=("seed","size"),mean_margin=("margin","mean"),
        mean_p_violence=("p","mean"))
    assert recovery.seed_judgments.eq(3).all()
    recovery.to_csv(args.output/"focus49_clip_recovery.csv")
    corrected=pairs[pairs["clip"].isin(subsets["all_49"])&pairs.reference_method.eq("original")&
                    pairs.outcome.eq("corrected")].merge(
        focus.drop(columns=["index","label"]),on=["clip","group","fold"],validate="many_to_one")
    corrected.to_csv(args.output/"focus49_corrected_judgments.csv",index=False)
    group30=predictions[predictions.group.eq(30)].copy()
    assert group30["clip"].nunique()==20 and group30.label.eq(0).all()
    originals=group30[group30.method.eq("original")]
    original_correct=originals.assign(correct=originals.margin.le(0)).groupby("clip").agg(
        original_correct_judgments=("correct","sum"),original_judgments=("correct","size"))
    assert original_correct.original_judgments.eq(12).all()
    all_correct=set(original_correct.index[original_correct.original_correct_judgments.eq(12)])
    expected_all_correct={f"rlvs/NV_{i}.mp4" for i in list(range(721,730))+[740]}
    assert all_correct==expected_all_correct
    group30=group30.merge(original_correct,on="clip",validate="many_to_one")
    group30["original_all_sources_and_seeds_correct"]=group30["clip"].isin(all_correct)
    group30["manual_violin_subset"]=group30["clip"].isin(args.violin_clips)
    group30["in_original_focus49"]=group30["clip"].isin(subsets["all_49"])
    group30.to_csv(args.output/"group30_all_predictions.csv.gz",index=False)
    group30.assign(correct=group30.margin.le(0)).groupby(
        ["source_condition","method","clip","fold","original_all_sources_and_seeds_correct",
         "manual_violin_subset","in_original_focus49"]).agg(
            correct_seeds=("correct","sum"),seed_judgments=("seed","size"),
            minimum_margin=("margin","min"),maximum_margin=("margin","max")).to_csv(
        args.output/"group30_clip_seed_summary.csv")
    subsets["group30_all_20"]=set(group30["clip"])
    subsets["group30_original_all_correct_10"]=all_correct
    subsets["outside_49_all_labels"]=set(predictions["clip"])-subsets["all_49"]
    subsets["outside_49_nonviolent"]=set(predictions.loc[predictions.label.eq(0),"clip"])-subsets["all_49"]
    rows=[]
    key=["source_condition","method","reference_method","seed"]
    for subset,clips in subsets.items():
        for index,g in pairs[pairs["clip"].isin(clips)].groupby(key):
            rows.append(dict(zip(key,index))|dict(subset=subset,unique_clips=len(clips),material_groups=g.group.nunique(),
                                                **helper.events(g)))
    events=pd.DataFrame(rows);events.to_csv(args.output/"subset_paired_events_by_seed.csv",index=False)
    rows=[]
    for subset,clips in subsets.items():
        if subset.startswith("outside") or subset.startswith("group30"):continue
        for (source,method),g in recovery.reset_index().query("clip in @clips").groupby(["source_condition","method"]):
            rows.append(dict(subset=subset,source_condition=source,method=method,unique_clips=len(g),
                             correct_judgments=int(g.correct_seeds.sum()),
                             corrected_in_at_least_one_seed=int(g.correct_seeds.gt(0).sum()),
                             corrected_in_all_three_seeds=int(g.correct_seeds.eq(3).sum()),
                             still_wrong_all_three_seeds=int(g.correct_seeds.eq(0).sum())))
    pd.DataFrame(rows).to_csv(args.output/"focus49_recovery_summary.csv",index=False)
    return focus,events


def write_readme(seeds,intervals,events,ranks,focus,args):
    lines=["# 冻结32维表示的线性头诊断：正式配对统计", "",
           "主分析为原C1的12个冻结学生；CE/scaled_C1/C01的36个来源模型仅作平行描述。没有重新训练CNN，也没有读取内部留出或外部视频。每个来源有original、正仿射margin_affine及linear32三个读出。", "",
           "## 主C1结果", "", "下列分数先逐折计算再平均四折和三个种子；错误计数是三个种子共2772次重复判断的合计，来自同一924条不同片、80素材组。", "",
           "| 头 | macro-F1 (%) | AUC | NLL | FP | FN | 高置信错误 / 高置信预测 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        g=seeds.loc["C1",method]
        lines.append(f"| {method} | {g.f1_percent.mean():.4f} | {g.auc.mean():.6f} | {g.nll.mean():.6f} | {int(g.false_positives.sum())} | {int(g.false_negatives.sum())} | {int(g.high_conf_errors.sum())} / {int(g.high_conf_predictions.sum())} |")
    lines += ["", "## 主C1配对比较", "", "区间为固定全部CNN、已拟合头和已选λ的95%素材组条件区间。正的净纠正表示少判错；NLL差越低越好。", "",
              "| 当前 − 参照 | ΔF1，点 [区间] | ΔAUC [区间] | ΔNLL [区间] | FP纠正/新增 | FN纠正/新增 | 净纠正 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method,reference in COMPARISONS:
        sub=intervals[(intervals.source_condition=="C1")&(intervals.method==method)&(intervals.reference_method==reference)].set_index("metric")
        e=events[(events.source_condition=="C1")&(events.method==method)&(events.reference_method==reference)]
        fmt=lambda metric,decimals:f"{sub.loc[metric,'delta']:+.{decimals}f} [{sub.loc[metric,'lower']:+.{decimals}f},{sub.loc[metric,'upper']:+.{decimals}f}]"
        lines.append(f"| {method} − {reference} | {fmt('f1_percent',4)} | {fmt('auc',6)} | {fmt('nll',6)} | {int(e.corrected_FP.sum())}/{int(e.introduced_FP.sum())} | {int(e.corrected_FN.sum())}/{int(e.introduced_FN.sum())} | {int(e.net_correct.sum()):+d} |")
    lines += ["", "## 三个种子与固定错误子集", "",
              "| C1 linear32 − original | ΔF1，点 | ΔAUC | ΔNLL | 净纠正 |",
              "|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        diff=seeds.loc["C1","linear32",seed]-seeds.loc["C1","original",seed]
        lines.append(f"| {seed} | {diff.f1_percent:+.4f} | {diff.auc:+.6f} | {diff.nll:+.6f} | {-int(diff.errors):+d} |")
    subset_events=read_csv(args.output/"subset_paired_events_by_seed.csv")
    subset_events=subset_events[(subset_events.source_condition=="C1")&subset_events.reference_method.eq("original")]
    subset_names={"all_49":"固定49片", "original_teacher_correct_31":"原教师正确31片",
                  "both_teachers_correct_19":"两个教师均正确19片", "manual_violin_subset":"确切小提琴7片",
                  "group30_original_all_correct_10":"同组原先12学生均对10片",
                  "outside_49_all_labels":"49片之外875片"}
    lines += ["", "以下子集只用于描述；子集重叠，不能相加。所有计数均跨三个种子累计。",
              "", "| 子集 | 头 | FP纠正/新增 | FN纠正/新增 | 净纠正 |", "|---|---|---:|---:|---:|"]
    for subset,label in subset_names.items():
        for method in ["margin_affine","linear32"]:
            e=subset_events[subset_events.subset.eq(subset)&subset_events.method.eq(method)]
            if not len(e):continue
            lines.append(f"| {label} | {method} | {int(e.corrected_FP.sum())}/{int(e.introduced_FP.sum())} | {int(e.corrected_FN.sum())}/{int(e.introduced_FN.sum())} | {int(e.net_correct.sum()):+d} |")
    recovered=read_csv(args.output/"focus49_corrected_judgments.csv")
    recovered=recovered[recovered.source_condition.eq("C1")&recovered.method.eq("linear32")]
    lines += ["", f"49片中，32维头在至少一个种子恢复了{recovered['clip'].nunique()}条不同片，共{len(recovered)}次判断。恢复片和种子如下：", ""]
    for clip,g in recovered.groupby("clip"):
        lines.append(f"- {clip}，素材组{int(g.group.iloc[0])}，种子{'、'.join(str(s) for s in sorted(g.seed))}。")
    concentration=read_json(args.output/"primary_group_concentration.json")
    lines += ["", f"C1的32维头在{concentration['net_positive_groups']}个素材组净纠正、{concentration['net_negative_groups']}组净新增错误、{concentration['net_zero_groups']}组净差为零。"
              f"新增错误次数最多的三个组占全部新增的{100*concentration['top_three_introduction_groups_share']:.2f}%。这是重复判断次数的集中度，并非F1的可加贡献。"]
    c1=ranks[(ranks.source_condition=="C1")&(ranks.method=="linear32")]
    valid=int(intervals.valid_resamples.iloc[0])
    lines += ["", "## 解释边界与检查", "",
              "- 全部48个原头与PR2归档逐片结果的判决、margin和折内AUC核对通过；48个正仿射头的折内AUC全部保持不变。",
              f"- C1的12个linear32读出中，{int((~c1.reproducible_by_one_original_margin_threshold).sum())}个的验证判决不能由原margin上的任何一个统一阈值完全复现。该结果只描述判决方式发生变化，不证明变化有益。",
              "- 49条持续非暴力误报中，原教师正确31，匹配8帧教师正确25，两者均正确19。19不是匹配教师单独正确的总数。子集均由旧错误选出，不能替代全部折外片的效果估计。",
              "- 既有CNN已见过所有外层训练标签，内层CV仅用于该冻结表示下的头选择；完整外层验证片未参与头拟合、标准化或选择。NLL选λ不是F1最优搜索，也不估计全部可恢复信息的上限。",
              f"- Bootstrap预抽{args.bootstrap_draws}次，{valid}次有效；缺少任一折真实类别而AUC不可定义的重抽统一排除。原fold内同组全部片、全部seed和全部方法共享重数。",
              "- 区间不包含重新训练CNN、重新拟合/选择头或种子总体不确定性；区间跨零不证明等效。",
              "- linear32主分数为折叠回原模型的float32头输出；margin_affine主分数为严格正仿射的float64输出，其float32部署误差另存，不把数值并列当成排序效果。", "",
              "## 文件", "",
              "- metrics_by_fold_seed.csv / metrics_by_seed.csv / metrics_seed_summary.csv：所有来源与头的完整指标。",
              "- differences_by_seed.csv / paired_group_intervals.csv：三个预定对比的每seed方向和条件区间。",
              "- paired_clips.csv.gz / paired_events_by_seed.csv / paired_events_by_group_seed.csv：完整逐片、逐组纠错与新增。",
              "- rank_and_threshold_by_fold_seed.csv：Spearman、折内AUC差及统一阈值可复现性。",
              "- focus49_membership_and_teachers.csv / focus49_predictions.csv.gz / focus49_clip_recovery.csv / focus49_recovery_summary.csv / focus49_corrected_judgments.csv：固定诊断子集追踪及纠正片的明确身份和seed。",
              "- subset_paired_events_by_seed.csv：49/31/25/19子集、49之外全部片及49之外非暴力片的纠错新增。",
              "- group30_all_predictions.csv.gz / group30_clip_seed_summary.csv：第30组全部20片、各来源×三个种子×三个头的逐片结果；确切小提琴7片与原先各来源各seed均判对10片分别标注。",
              "- paired_events_by_group_all_seeds.csv / primary_group_contributions.csv / primary_group_concentration.json：按素材组汇总的纠正与新增，作为错误次数贡献，不解释为F1的可加分解。",
              "- input_checks.csv / source_artifact_hashes.csv / scope.json：核对与范围。", ""]
    (args.output/"README.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--heads",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--bootstrap-draws",default=2000,type=int)
    parser.add_argument("--bootstrap-seed",default=1121206,type=int)
    parser.add_argument("--violin-clips",nargs="*",default=[])
    args=parser.parse_args()
    args.repo=args.repo.resolve();args.heads=args.heads.resolve();args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    canonical=read_csv(args.repo/"experiments/video_kd_pilot/grouped_v2/manifest.csv")
    canonical=canonical[canonical.dataset.eq("rlvs_full")&canonical.fold.ge(0)]
    assert len(canonical)==924 and canonical.group.nunique()==80 and canonical["clip"].is_unique
    assert canonical.groupby("group").fold.nunique().eq(1).all()
    helper_path=args.repo/"experiments/video_kd_pilot/teacher_scale_control/analysis/aggregate.py"
    helper=helper_module(helper_path)
    predictions,audits,artifacts=load_predictions(args,canonical)
    pilot=args.repo/"experiments/video_kd_pilot"
    auxiliary=[pilot/"grouped_v2/manifest.csv",pilot/"teacher_scale_control/analysis/nonviolent_review_candidates.csv",
               pilot/"pretrained_teacher/teacher_logits.csv.gz",pilot/"matched_student/teacher_margins.csv.gz",
               pilot/"teacher_scale_review/nonviolent_content.csv"]
    artifacts=pd.concat([artifacts,pd.DataFrame([dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)
                                               for p in auxiliary if p.exists()])],ignore_index=True)
    predictions.to_csv(args.output/"predictions_all_heads.csv.gz",index=False)
    audits.to_csv(args.output/"input_checks.csv",index=False)
    artifacts.to_csv(args.output/"source_artifact_hashes.csv",index=False)
    scores,seeds,differences=score_tables(predictions,helper,args.output)
    pairs,events=paired_tables(predictions,helper,args.output)
    group_contributions(pairs,helper,args.output)
    ranks=rank_and_threshold(predictions,args.output)
    focus,subset_events=focus_subsets(predictions,pairs,helper,args)
    intervals=helper.bootstrap(predictions,canonical,args.output,args.bootstrap_draws,args.bootstrap_seed)
    intervals["source_condition"]=intervals.condition.str.split("|").str[0]
    intervals["method"]=intervals.condition.str.split("|").str[1]
    intervals["reference_method"]=intervals.reference.str.split("|").str[1]
    intervals["scope"]="fixed_backbones_fitted_heads_selected_lambdas_group_weights_shared_across_seeds"
    means=seeds.groupby(["source_condition","method"]).mean()
    for row in intervals.itertuples():
        expected=means.loc[(row.source_condition,row.method),row.metric]-means.loc[(row.source_condition,row.reference_method),row.metric]
        assert abs(row.delta-expected)<1e-9
    intervals.to_csv(args.output/"paired_group_intervals.csv",index=False)
    scope=dict(complete=True,primary_source="C1",descriptive_sources=["CE","scaled_C1","C01"],
               backbone_models=48,new_heads=96,methods=METHODS,seeds=SEEDS,folds=list(range(4)),
               unique_development_clips=924,material_groups=80,judgments_per_source_head=2772,
               original_head_argmax_differences=0,affine_within_fold_auc_differences=0,
               main_score="linear32=native_float32_head; margin_affine=strict_float64_positive_affine; original=archived_original",
               metric_helper=str(helper_path),metric_helper_sha256=sha(helper_path),script_sha256=sha(Path(__file__)),
               original_focus_clips=49,original_teacher_correct=31,matched_teacher_correct=25,both_teachers_correct=19,
               manual_violin_clips=args.violin_clips,subsets_used_for_selection=False,
               heldout_or_external_read=False,bootstrap_requested=args.bootstrap_draws,
               bootstrap_valid=int(intervals.valid_resamples.iloc[0]),bootstrap_seed=args.bootstrap_seed,
               bootstrap_scope="within original fold, material groups; identical multiplicities for every seed and head; fixed trained/fitted models and selected regularization",
               inference_scope="development diagnostic only; no retraining or seed-population uncertainty; selected error subsets descriptive",
               threshold_reproducibility_scope="Fits no classifier and uses no true labels; only asks whether new decisions are monotone in old scores")
    (args.output/"scope.json").write_text(json.dumps(scope,ensure_ascii=False,indent=2)+"\n")
    write_readme(seeds,intervals,events,ranks,focus,args)
    print(seeds.loc["C1"].round(6).to_string())
    print(intervals[(intervals.source_condition=="C1")&intervals.metric.isin(["f1_percent","auc","nll"])].to_string(index=False))
    print(json.dumps(scope,ensure_ascii=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
