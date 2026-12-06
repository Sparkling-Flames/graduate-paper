"""Development-only, frozen-prediction diagnostics for the 19,258-param student.

Inputs: the archived 924-clip development predictions only. No held-out or
external predictions, video features, weights, or new neural-network training.
"""
import argparse
from pathlib import Path
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, roc_auc_score, r2_score
from sklearn.model_selection import StratifiedGroupKFold


CV_SEED = 1121206
BOOT_SEED = 1121211
TEMPERATURES = (2, 8)


def choose_threshold(y, p, objective="macro_f1"):
    """Exact macro-F1 threshold; ties prefer the threshold nearest 0.5.

    The deployment rule remains p >= selected threshold. Equal scores are
    never separated. Only the calibration portion's labels are used.
    """
    order = np.argsort(p)[::-1]
    scores, labels = p[order], y[order]
    cuts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1, len(scores)]
    tp = np.r_[0, np.cumsum(labels)][cuts]
    fp, fn = cuts - tp, labels.sum() - tp
    tn = len(labels) - labels.sum() - fp
    score = (.5 * (2 * tp / np.maximum(1, 2 * tp + fp + fn)
                   + 2 * tn / np.maximum(1, 2 * tn + fp + fn))
             if objective == "macro_f1" else (tp+tn)/len(labels))
    thresholds = np.r_[np.nextafter(scores[0], np.inf), scores[cuts[1:] - 1]]
    best = np.flatnonzero(score == score.max())
    return float(thresholds[best[np.argmin(abs(thresholds[best] - .5))]])


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def event_summary(g):
    ce_correct = g.ce.gt(.5).eq(g.label)
    kd_correct = g.p.gt(.5).eq(g.label)
    teacher_correct = g.teacher.gt(0).eq(g.label)
    fixed = (~ce_correct & kd_correct).sum()
    added = (ce_correct & ~kd_correct).sum()
    opportunity = (~ce_correct & teacher_correct).sum()
    return dict(
        judgments=len(g), distinct_clips=g["clip"].nunique(),
        ce_wrong=int((~ce_correct).sum()), ce_right=int(ce_correct.sum()),
        corrected=int(fixed), introduced=int(added), net_correct=int(fixed-added),
        correction_rate=safe_rate(fixed, (~ce_correct).sum()),
        break_rate=safe_rate(added, ce_correct.sum()),
        teacher_can_fix=int(opportunity),
        recovered_teacher_opportunity=int((~ce_correct & teacher_correct & kd_correct).sum()),
        new_error_teacher_correct=int((ce_correct & ~kd_correct & teacher_correct).sum()),
        median_ce_signed_margin=float(np.median((2*g.label-1)*logit(g.ce))),
        median_teacher_signed_margin=float(np.median((2*g.label-1)*g.teacher)),
        median_logit_change=float(np.median(logit(g.p)-logit(g.ce))),
    )


def aggregate_events(data):
    d = data.copy()
    d["ce_confidence"] = np.maximum(d.ce, 1-d.ce)
    d["teacher_confidence"] = expit(np.abs(d.teacher))
    d["teacher_correct"] = d.teacher.gt(0).eq(d.label)
    bins = [.5, .6, .8, .95, 1.00000001]
    labels = ["[0.50,0.60)", "[0.60,0.80)", "[0.80,0.95)", "[0.95,1.00]"]
    d["ce_conf_bin"] = pd.cut(d.ce_confidence, bins, labels=labels, right=False)
    d["teacher_conf_bin"] = pd.cut(d.teacher_confidence, bins, labels=labels, right=False)
    records = []
    specifications = [
        ("class", ["label"]),
        ("ce_confidence", ["ce_conf_bin"]),
        ("class_ce_confidence", ["label", "ce_conf_bin"]),
        ("teacher_correctness", ["teacher_correct"]),
        ("class_teacher_correctness", ["label", "teacher_correct"]),
        ("teacher_confidence", ["teacher_conf_bin"]),
    ]
    for name, extra in specifications:
        keys = ["rule", "T", *extra]
        for values, g in d.groupby(keys, observed=True):
            records.append(dict(stratum=name, **dict(zip(keys, values)), **event_summary(g)))
    pd.DataFrame(records).to_csv(OUT / "error_strata.csv", index=False)
    groups = []
    for (rule, t, fold, group, label), g in d.groupby(["rule", "T", "fold", "group", "label"]):
        groups.append(dict(rule=rule, T=t, fold=fold, group=group, label=label,
                           **event_summary(g)))
    pd.DataFrame(groups).to_csv(OUT / "group_effects.csv", index=False)


def create_cv_membership(data):
    clips = data[["clip", "group", "label", "fold"]].drop_duplicates().copy()
    assert len(clips) == 924 and clips["clip"].is_unique
    assert clips.group.nunique() == 80
    assert clips.groupby("group").fold.nunique().eq(1).all()
    clips["post_fold"] = -1
    for fold, g in clips.groupby("fold"):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=CV_SEED+int(fold))
        for k, (tr, te) in enumerate(cv.split(g, g.label, g.group)):
            assert set(g.group.iloc[tr]).isdisjoint(g.group.iloc[te])
            assert g.label.iloc[tr].nunique() == 2
            clips.loc[g.index[te], "post_fold"] = k
    assert clips.post_fold.ge(0).all()
    assert clips.groupby("group").post_fold.nunique().eq(1).all()
    clips.to_csv(OUT / "cv_membership.csv", index=False)
    return clips


def model_metrics(g):
    y = g.label.to_numpy()
    ce, kd = g.ce.to_numpy() > .5, g.p.to_numpy() > .5
    affine = g.affine_logit.to_numpy() > 0
    shifted = g.shift_logit.to_numpy() > 0
    mimic = g.ce_mimic_pred.to_numpy()
    changed = ce != kd
    reconstruction_change = ce != affine
    overlap = changed & (affine == kd)
    f1 = lambda pred: 100*f1_score(y, pred, average="macro")
    return dict(
        ce_f1=f1(ce), kd_f1=f1(kd),
        ce_cal_f1=f1(g.ce_cal_pred), kd_cal_f1=f1(g.kd_cal_pred),
        affine_f1=f1(affine), shift_f1=f1(shifted),
        mimic_f1=f1(mimic),
        ce_auc=roc_auc_score(y, g.ce), kd_auc=roc_auc_score(y, g.p),
        ce_kd_spearman=spearmanr(g.ce, g.p).statistic,
        ce_kd_within_class_rho=np.mean([spearmanr(z.ce,z.p).statistic for _,z in g.groupby("label")]),
        logit_change_median=float(np.median(logit(g.p)-logit(g.ce))),
        affine_logit_r2=r2_score(logit(g.p),g.affine_logit),
        shift_logit_r2=r2_score(logit(g.p),g.shift_logit),
        ce_kd_agreement=float((ce==kd).mean()),
        affine_kd_agreement=float((affine==kd).mean()),
        mimic_kd_agreement=float((mimic==kd).mean()),
        actual_changes=int(changed.sum()), affine_changes=int(reconstruction_change.sum()),
        affine_change_overlap=int(overlap.sum()),
        mimic_changes=int((ce!=mimic).sum()),
        mimic_change_overlap=int((changed&(mimic==kd)).sum()),
        affine_changed_recall=safe_rate(overlap.sum(),changed.sum()),
        affine_changed_precision=safe_rate(overlap.sum(),reconstruction_change.sum()),
        actual_corrected=int(((ce!=y)&(kd==y)).sum()),
        actual_introduced=int(((ce==y)&(kd!=y)).sum()),
        affine_corrected=int(((ce!=y)&(affine==y)).sum()),
        affine_introduced=int(((ce==y)&(affine!=y)).sum()),
        ce_recall0=float((~ce[y==0]).mean()), ce_recall1=float(ce[y==1].mean()),
        kd_recall0=float((~kd[y==0]).mean()), kd_recall1=float(kd[y==1].mean()),
        ce_cal_recall0=float((~g.ce_cal_pred.to_numpy()[y==0]).mean()),
        ce_cal_recall1=float(g.ce_cal_pred.to_numpy()[y==1].mean()),
        kd_cal_recall0=float((~g.kd_cal_pred.to_numpy()[y==0]).mean()),
        kd_cal_recall1=float(g.kd_cal_pred.to_numpy()[y==1].mean()),
    )


def crossfit_diagnostics(data, membership):
    d = data.merge(membership[["clip", "post_fold"]], on="clip", validate="many_to_one")
    outputs, fits, scores = [], [], []
    for (rule, t, fold, seed), part in d.groupby(["rule", "T", "fold", "seed"]):
        g = part.copy().reset_index(drop=True)
        ce_logit = logit(g.ce.to_numpy())
        kd_logit = logit(g.p.to_numpy())
        y = g.label.to_numpy()
        g["ce_cal_pred"] = False
        g["kd_cal_pred"] = False
        g["ce_mimic_pred"] = False
        g["affine_logit"] = np.nan
        g["shift_logit"] = np.nan
        for k in range(5):
            tr = g.post_fold.ne(k).to_numpy()
            te = ~tr
            assert set(g.group[tr]).isdisjoint(g.group[te])
            ce_cut = choose_threshold(y[tr], g.ce.to_numpy()[tr])
            kd_cut = choose_threshold(y[tr], g.p.to_numpy()[tr])
            # An additional score-only check targets decisions, not squared
            # logit error: fit CE threshold to the KD decisions on OTHER groups.
            mimic_cut = choose_threshold((g.p.to_numpy()[tr]>.5).astype(int),
                                         g.ce.to_numpy()[tr],objective="agreement")
            # Score-only reconstruction: fitting uses NO labels. Positive slope
            # is the monotone global scale/bias hypothesis being diagnosed.
            affine = LinearRegression(positive=True).fit(ce_logit[tr,None],kd_logit[tr])
            shift = float(np.mean(kd_logit[tr]-ce_logit[tr]))
            g.loc[te,"ce_cal_pred"] = g.ce.to_numpy()[te] >= ce_cut
            g.loc[te,"kd_cal_pred"] = g.p.to_numpy()[te] >= kd_cut
            g.loc[te,"ce_mimic_pred"] = g.ce.to_numpy()[te] >= mimic_cut
            g.loc[te,"affine_logit"] = affine.predict(ce_logit[te,None])
            g.loc[te,"shift_logit"] = ce_logit[te]+shift
            fits.append(dict(rule=rule,T=t,fold=fold,seed=seed,post_fold=k,
                             calibration_clips=int(tr.sum()),evaluation_clips=int(te.sum()),
                             calibration_groups=int(g.group[tr].nunique()),evaluation_groups=int(g.group[te].nunique()),
                             ce_threshold=ce_cut,kd_threshold=kd_cut,
                             ce_mimic_kd_threshold=mimic_cut,
                             affine_intercept=float(affine.intercept_),affine_slope=float(affine.coef_[0]),
                             constant_logit_shift=shift))
        assert np.isfinite(g[["affine_logit","shift_logit"]].to_numpy()).all()
        outputs.append(g)
        scores.append(dict(rule=rule,T=t,fold=fold,seed=seed,**model_metrics(g)))
    outputs = pd.concat(outputs,ignore_index=True)
    outputs.to_csv(OUT / "postprocessing_predictions.csv.gz",index=False)
    pd.DataFrame(fits).to_csv(OUT / "postprocessing_folds.csv",index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "model_metrics.csv",index=False)
    pooled = scores.groupby(["rule","T"])[[
        "actual_changes","affine_changes","affine_change_overlap",
        "mimic_changes","mimic_change_overlap"]].sum()
    pooled["affine_changed_recall"] = pooled.affine_change_overlap/pooled.actual_changes
    pooled["mimic_changed_recall"] = pooled.mimic_change_overlap/pooled.actual_changes
    pooled["mimic_changed_precision"] = pooled.mimic_change_overlap/pooled.mimic_changes
    pooled.to_csv(OUT / "decision_reconstruction_summary.csv")
    means = scores.drop(columns=["fold","seed"]).groupby(["rule","T"]).mean(numeric_only=True)
    means["default_kd_minus_ce_f1"] = means.kd_f1-means.ce_f1
    means["calibrated_kd_minus_ce_f1"] = means.kd_cal_f1-means.ce_cal_f1
    means["kd_minus_ce_auc"] = means.kd_auc-means.ce_auc
    means.to_csv(OUT / "summary.csv")
    return outputs, scores, means


def conditional_intervals(data, membership):
    """Paired cluster resampling, stratified by the original outer fold.

    All base-model and postprocessing predictions are treated as fixed. These
    intervals do not include model-training or calibration-fitting uncertainty.
    """
    groups = membership[["group","fold"]].drop_duplicates().sort_values("group")
    group_index = pd.Index(groups.group)
    rng = np.random.default_rng(BOOT_SEED)
    w = np.zeros((2000,len(groups)),dtype=int)
    for fold, g in groups.groupby("fold"):
        ix = group_index.get_indexer(g.group)
        w[:,ix] = rng.multinomial(len(ix),np.ones(len(ix))/len(ix),2000)
    valid = np.ones(len(w), dtype=bool)
    for fold, g in membership.groupby("fold"):
        for label in (0,1):
            counts = g[g.label.eq(label)].groupby("group").size().reindex(group_index,fill_value=0).to_numpy()
            valid &= (w@counts)>0
    w = w[valid]
    w = np.vstack([np.ones(len(groups),dtype=int),w])
    results=[]
    for (rule,t), subset in data.groupby(["rule","T"]):
        values={name:[] for name in ["ce","kd","ce_cal","kd_cal","affine","shift"]}
        for (fold,seed),g in subset.groupby(["fold","seed"]):
            ix=group_index.get_indexer(g.group)
            y=g.label.to_numpy()
            variants={"ce":g.ce.to_numpy()>.5,"kd":g.p.to_numpy()>.5,
                      "ce_cal":g.ce_cal_pred.to_numpy(),"kd_cal":g.kd_cal_pred.to_numpy(),
                      "affine":g.affine_logit.to_numpy()>0,"shift":g.shift_logit.to_numpy()>0}
            for name,pred in variants.items():
                counts=np.bincount(4*ix+2*y+pred,minlength=4*len(groups)).reshape(-1,4)
                tn,fp,fn,tp=(w@counts).T
                f1=100*(tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn))
                values[name].append(f1)
        means={name:np.mean(v,axis=0) for name,v in values.items()}
        for name,left,right in [("KD_minus_CE_default","kd","ce"),
                                ("KD_minus_CE_crossfit_threshold","kd_cal","ce_cal"),
                                ("KD_threshold_gain","kd_cal","kd"),
                                ("CE_threshold_gain","ce_cal","ce"),
                                ("KD_minus_affine_CE_reconstruction","kd","affine")]:
            diff=means[left]-means[right]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            results.append(dict(rule=rule,T=t,contrast=name,delta_f1_pp=diff[0],lower=lo,upper=hi,
                                resamples=len(w)-1,scope="conditional_on_all_frozen_predictions"))
    pd.DataFrame(results).to_csv(OUT / "paired_intervals.csv",index=False)


def main(repo, output):
    global OUT
    repo = Path(repo).resolve()
    OUT = Path(output).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    source = repo / "experiments/video_kd_pilot/temperature_review/development_predictions.csv.gz"
    data = pd.read_csv(source)
    assert set(data.rule)=={"fixed30","selected"}
    assert data.groupby(["rule","T","fold","seed","clip"]).size().eq(1).all()
    data = data[data["T"].isin(TEMPERATURES)].copy()
    assert len(data)==924*3*2*2
    assert data.groupby(["rule","T","seed"]).size().eq(924).all()
    assert data.groupby(["rule","T","seed"]).group.nunique().eq(80).all()
    assert data.groupby(["rule","fold","seed","clip"]).ce.nunique().eq(1).all()
    assert data.groupby(["fold","clip"]).teacher.nunique().eq(1).all()
    # Logits are recovered exactly from the archived probabilities; no clipping
    # is needed on these predictions, and no probability trajectory is inferred.
    assert ((data[["p","ce"]]>0)&(data[["p","ce"]]<1)).all().all()
    assert np.isfinite(data[["p","ce","teacher"]]).all().all()
    membership=create_cv_membership(data)
    aggregate_events(data)
    predictions,scores,means=crossfit_diagnostics(data,membership)
    conditional_intervals(predictions,membership)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    scope=dict(repository_commit=commit,input_file=str(source.relative_to(repo)),
               unique_development_clips=924,material_groups=80,seeds=3,
               primary_rule="fixed30",sensitivity_rule="selected",temperatures=list(TEMPERATURES),
               held_out_or_external_prediction_files_read=False,
               new_neural_network_training=False,
               postprocessing="5 group folds within each of the original 4 validation folds; same membership across seeds and T",
               threshold_fit="macro-F1 using calibration-group labels only; evaluated on disjoint groups",
               affine_fit="nonnegative-slope CE-to-KD logit regression on calibration-group scores only; no labels",
               threshold_mimic_fit="CE threshold maximizing agreement with KD decisions on calibration groups; no true labels",
               confidence_bins=[.5,.6,.8,.95,1],cv_seed_base=CV_SEED,bootstrap_seed=BOOT_SEED,
               limitation="exploratory frozen-model mechanism diagnosis; selected checkpoints previously used development labels; not unbiased new-model performance")
    (OUT/"scope.json").write_text(json.dumps(scope,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(means[["ce_f1","kd_f1","ce_cal_f1","kd_cal_f1","ce_auc","kd_auc",
                 "ce_kd_spearman","affine_logit_r2","affine_changed_recall","affine_changed_precision"]].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Repository root")
    parser.add_argument("--output", type=Path, required=True, help="Directory for diagnostic outputs")
    args = parser.parse_args()
    main(args.repo, args.output)
