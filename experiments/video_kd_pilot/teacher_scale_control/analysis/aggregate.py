"""Validate 48 paired, fixed-epoch30 students and compare training/output scales.

Default writes inventory only. --stage report requires all four conditions,
four folds and the three original seeds; no incomplete performance table.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch


SEEDS = [20261121, 20261122, 20261123]
CONDITIONS = ["CE", "C1", "scaled_C1", "C01"]
ALL_CONDITIONS = CONDITIONS + ["posthoc_C1"]
LOG19 = float(np.log(19.0))
ID = ["fold", "seed", "clip", "group", "label"]
SCORE_METRICS = ["f1_percent", "auc", "nll", "accuracy_percent", "recall0_percent", "recall1_percent",
                 "false_positive_rate_percent", "false_negative_rate_percent", "high_conf_error_percent",
                 "high_conf_coverage_percent"]
COUNT_METRICS = ["clips", "errors", "false_positives", "false_negatives", "high_conf_errors",
                 "high_conf_false_positives", "high_conf_false_negatives", "high_conf_predictions"]
CONTRASTS = [("C1", "CE"), ("scaled_C1", "CE"), ("C01", "CE"),
             ("scaled_C1", "C1"), ("C01", "scaled_C1"), ("C01", "C1"),
             ("posthoc_C1", "C1"), ("scaled_C1", "posthoc_C1"), ("C01", "posthoc_C1")]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@lru_cache(None)
def canonical_state_schema(repo):
    path = repo/"experiments/video_kd_pilot/cloud_followup_20261206/training_extension/fixed_student_kd.py"
    spec = importlib.util.spec_from_file_location("_scale_audit_fixed_student", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.reference_module(repo).Model(8)
    assert sum(p.numel() for p in model.parameters()) == 19258
    return {name:(tuple(value.shape), value.dtype) for name,value in model.state_dict().items()}


@lru_cache(None)
def expected_batch_stream(seed, clips):
    rng = np.random.default_rng(seed+10000)
    digest = hashlib.sha256()
    for _ in range(30):
        digest.update(rng.permutation(clips).tobytes())
        digest.update((rng.random(clips)<.5).tobytes())
    return digest.hexdigest()


def metric_values(g):
    y = g.label.to_numpy(dtype=int)
    margin = g.margin.to_numpy(dtype=float)
    pred, high = margin > 0, np.abs(margin) >= LOG19
    wrong = pred != y
    fp, fn = int((wrong & (y == 0)).sum()), int((wrong & (y == 1)).sum())
    return dict(f1_percent=100*f1_score(y, pred, average="macro"), auc=roc_auc_score(y, margin),
                nll=float(np.logaddexp(0, -(2*y-1)*margin).mean()),
                accuracy_percent=100*float((~wrong).mean()),
                recall0_percent=100*float((~pred[y == 0]).mean()),
                recall1_percent=100*float(pred[y == 1].mean()),
                false_positive_rate_percent=100*fp/int((y == 0).sum()),
                false_negative_rate_percent=100*fn/int((y == 1).sum()),
                high_conf_error_percent=100*float((wrong & high).mean()),
                high_conf_coverage_percent=100*float(high.mean()),
                high_conf_error_rate_given_high=float((wrong & high).sum()/high.sum()) if high.any() else np.nan,
                clips=len(g), errors=int(wrong.sum()), false_positives=fp, false_negatives=fn,
                high_conf_errors=int((wrong & high).sum()),
                high_conf_false_positives=int((wrong & high & (y == 0)).sum()),
                high_conf_false_negatives=int((wrong & high & (y == 1)).sum()),
                high_conf_predictions=int(high.sum()))


def target_hashes(repo, scale_path, canonical):
    pilot = repo / "experiments/video_kd_pilot"
    paths = {"C1": pilot / "pretrained_teacher/teacher_logits.csv.gz",
             "C01": pilot / "cloud_followup_20261206/head_targets/teacher_C0p1_training_logits.csv.gz",
             "scaled_C1": scale_path.parent / "scaled_C1_training_logits.csv.gz"}
    hashes = {}
    for condition, path in paths.items():
        all_rows = pd.read_csv(path)
        for fold in range(4):
            train = canonical[canonical.fold.ne(fold)]
            rows = all_rows[all_rows.fold.eq(fold)].set_index("clip", verify_integrity=True).loc[train["clip"]]
            assert np.array_equal(rows.clip_fold.to_numpy(), train.fold.to_numpy())
            assert np.array_equal(rows.label.to_numpy(), train.label.to_numpy())
            margins = rows[["raw", "flip"]].to_numpy(dtype=np.float32)
            targets = np.stack([-margins/2, margins/2], axis=-1)
            hashes[condition, fold] = tensor_hash(targets)
    return hashes, {condition: dict(path=str(path), sha256=sha(path)) for condition, path in paths.items()}


def validate_run(folder, condition, fold, seed, canonical, expected_targets, source_hash, state_schema):
    config, done = read_json(folder/"config.json"), read_json(folder/"done.json")
    cfg, provenance = config["config"], config["provenance"]
    assert config["seed"] == done["seed"] == seed
    assert provenance["fold"] == fold
    assert cfg["epochs"] == done["epochs"] == 30
    assert cfg["selection_epochs"] == [30] and done["selected_epoch"] == 30
    assert cfg["temperature"] == 2 and cfg["feature_weight"] == 0
    assert cfg["kd_until_epoch"] is None and cfg["refresh_bn"] and done["selection_refresh_bn"]
    assert cfg["batch_size"] == 32 and cfg["learning_rate"] == .001 and cfg["weight_decay"] == .0001
    assert cfg["ce_weight"] == (1 if condition == "CE" else .5)
    assert cfg["logit_weight"] == (0 if condition == "CE" else .5)
    assert config["student_parameters"] == done["parameters"] == 19258 and done["projection_parameters"] == 0
    assert config["canonical_train_sha256"] == source_hash["canonical"]
    assert config["extension_sha256"] == source_hash["extension"]
    assert config["device"] == done["device"] == "cpu" and not done["bf16"]
    assert config["torch_version"] == done["pytorch"] and config["threads"] == done["threads"]
    assert not provenance["held_out_pixels_read"] and not provenance["input_matching_performed"]
    assert config["inputs_sha256"]["teacher_features"] is None
    expected_target = None if condition == "CE" else expected_targets[condition, fold]
    assert config["inputs_sha256"]["teacher_logits"] == expected_target, (condition, fold, "teacher targets")

    member = pd.read_csv(folder/"membership.csv")
    cols = ["clip", "index", "label", "group", "fold"]
    assert len(member) == 924 and member["clip"].is_unique and member.group.nunique() == 80
    pd.testing.assert_frame_equal(member[cols].sort_values("clip").reset_index(drop=True),
                                  canonical[cols].sort_values("clip").reset_index(drop=True), check_dtype=False)
    assert member.groupby("group").role.nunique().eq(1).all()
    assert set(member.role) == {"train", "val"}
    assert (member.role.eq("val") == member.fold.eq(fold)).all()
    member_hash = hashlib.sha256(member[cols+["role"]].to_csv(index=False).encode()).hexdigest()
    assert member_hash == provenance["membership_sha256"]
    assert done["train_clips"] == member.role.eq("train").sum()
    assert done["val_clips"] == member.role.eq("val").sum()
    assert done["batch_stream_sha256"] == expected_batch_stream(seed, int(done["train_clips"]))

    predictions = pd.read_csv(folder/"validation_predictions.csv.gz")
    assert predictions.epoch.eq(30).all() and predictions.seed.eq(seed).all() and predictions.fold.eq(fold).all()
    val = member[member.role.eq("val")]
    assert len(predictions) == len(val) and predictions["clip"].is_unique
    pd.testing.assert_frame_equal(predictions[cols].sort_values("clip").reset_index(drop=True),
                                  val[cols].sort_values("clip").reset_index(drop=True), check_dtype=False)
    assert np.isfinite(predictions[["p", "logit0", "logit1"]]).all().all()
    # pandas serializes float32 logits with round-trip float32 decimals. Recover
    # those bits first, then subtract in float64 as the trainer's softmax does.
    logits = predictions[["logit0", "logit1"]].to_numpy(dtype=np.float32).astype(np.float64)
    predictions["margin"] = logits[:, 1]-logits[:, 0]
    assert np.allclose(predictions.p, expit(predictions.margin), atol=2e-7, rtol=2e-7)
    assert np.array_equal(predictions.p > .5, predictions.margin > 0)
    scores = metric_values(predictions)
    development = pd.read_csv(folder/"development.csv")
    assert len(development) == 1 and development.epoch.iloc[0] == 30 and development.refresh_bn.all()
    saved = development.iloc[0]
    assert abs(scores["f1_percent"]/100-saved.val_f1) < 1e-10
    # Trainer records AUC of float64 softmax probabilities; report AUC uses the
    # unsaturated margin. Validate the stored statistic against its own input.
    saved_probability_auc = roc_auc_score(predictions.label, predictions.p)
    assert abs(saved_probability_auc-saved.val_auc) < 1e-10
    assert abs(scores["nll"]-saved.val_nll) < 2e-6
    assert abs(done["val_f1"]-saved.val_f1) < 1e-12 and abs(done["val_nll"]-saved.val_nll) < 1e-12
    curves = pd.read_csv(folder/"curves.csv")
    assert curves.epoch.tolist() == list(range(1,31))
    assert np.isfinite(curves[["loss", "ce", "logit_kd_t2", "feature_kd"]]).all().all()
    states = {}
    for filename in ["best.pt", "epoch_30.pt", "last.pt"]:
        state = torch.load(folder/filename, weights_only=True, map_location="cpu")
        actual = sum(t.numel() for key,t in state.items() if key.endswith((".weight", ".bias")))
        assert actual == 19258
        assert {name:(tuple(value.shape), value.dtype) for name,value in state.items()} == state_schema
        assert all(torch.isfinite(value).all() for value in state.values())
        states[filename] = state
    assert all(torch.equal(states["last.pt"][key],states["epoch_30.pt"][key]) for key in state_schema)
    assert all(torch.equal(states["best.pt"][key],states["epoch_30.pt"][key]) for key in state_schema
               if not key.endswith(("running_mean","running_var")))

    inputs = config["inputs_sha256"]
    meta = dict(condition=condition, fold=fold, seed=seed, folder=str(folder),
                initialization=done["initial_state_sha256"], batch_stream=done["batch_stream_sha256"],
                membership=provenance["membership_sha256"], canonical_source=config["canonical_train_sha256"],
                extension_source=config["extension_sha256"], pytorch=done["pytorch"], threads=done["threads"],
                target_hash=expected_target, **{key: inputs[key] for key in ["train_x", "train_y", "val_x", "val_y"]},
                auc_margin=scores["auc"], auc_recorded_probability=saved_probability_auc,
                best_sha256=sha(folder/"best.pt"), epoch30_sha256=sha(folder/"epoch_30.pt"),
                predictions_sha256=sha(folder/"validation_predictions.csv.gz"))
    return meta, predictions.assign(condition=condition)


def check_pairing(meta):
    checks = []
    keys = ["initialization", "batch_stream", "membership", "canonical_source", "extension_source",
            "pytorch", "threads", "train_x", "train_y", "val_x", "val_y"]
    for (fold, seed), part in meta.groupby(["fold", "seed"]):
        for key in keys:
            assert part[key].nunique(dropna=False) == 1, (fold, seed, key)
        checks.append(dict(fold=fold, seed=seed, completed_conditions=len(part), paired=True,
                           student_parameters=19258, epoch=30, checkpoint_selection=False))
    for (fold,condition),part in meta.groupby(["fold","condition"]):
        assert part.target_hash.nunique(dropna=False) == 1, (fold,condition,"target differs by seed")
    return pd.DataFrame(checks)


def add_posthoc(predictions, scales):
    post = predictions[predictions.condition.eq("C1")].copy()
    post["original_margin"] = post.margin
    post["margin"] *= post.fold.map(scales)
    post["p"] = expit(post.margin)
    post["logit0"], post["logit1"] = -post.margin/2, post.margin/2
    post["condition"] = "posthoc_C1"
    assert np.array_equal(post.margin > 0, post.original_margin > 0)
    for _,g in post.groupby(["fold", "seed"]):
        assert roc_auc_score(g.label, g.margin) == roc_auc_score(g.label, g.original_margin)
    return pd.concat([predictions, post.drop(columns="original_margin")], ignore_index=True)


def events(g):
    y = g.label.to_numpy()
    current, reference = g.margin.to_numpy() > 0, g.reference_margin.to_numpy() > 0
    good, old_good = current == y, reference == y
    corrected, introduced = ~old_good & good, old_good & ~good
    old_high_error = ~old_good & (np.abs(g.reference_margin.to_numpy()) >= LOG19)
    new_high_error = ~good & (np.abs(g.margin.to_numpy()) >= LOG19)
    return dict(judgments=len(g), corrected=int(corrected.sum()), introduced=int(introduced.sum()),
                net_correct=int(corrected.sum()-introduced.sum()),
                corrected_FP=int((corrected & (y == 0)).sum()), introduced_FP=int((introduced & (y == 0)).sum()),
                corrected_FN=int((corrected & (y == 1)).sum()), introduced_FN=int((introduced & (y == 1)).sum()),
                reference_errors=int((~old_good).sum()), current_errors=int((~good).sum()),
                both_wrong=int((~good & ~old_good).sum()), both_correct=int((good & old_good).sum()),
                reference_high_conf_errors=int(old_high_error.sum()), current_high_conf_errors=int(new_high_error.sum()),
                high_conf_errors_reclassified_correct=int((old_high_error & good).sum()),
                high_conf_errors_still_wrong_now_less_confident=int((old_high_error & ~good & ~new_high_error).sum()),
                high_conf_errors_persistent=int((old_high_error & new_high_error).sum()),
                high_conf_errors_from_previously_correct=int((old_good & new_high_error).sum()),
                high_conf_errors_from_previous_low_conf_errors=int((~old_good & ~old_high_error & new_high_error).sum()))


def paired_tables(predictions, output):
    pairs = []
    for condition, reference in CONTRASTS:
        right = predictions[predictions.condition.eq(reference)][ID+["margin", "p"]].rename(
            columns={"margin": "reference_margin", "p": "reference_p"})
        left = predictions[predictions.condition.eq(condition)]
        joined = left.merge(right, on=ID, validate="one_to_one").assign(reference=reference)
        y = joined.label.to_numpy()
        old_good, good = (joined.reference_margin > 0) == y, (joined.margin > 0) == y
        joined["outcome"] = np.select([old_good & good, ~old_good & ~good, ~old_good & good],
                                       ["both_correct", "both_wrong", "corrected"], default="introduced")
        joined["reference_nll"] = np.logaddexp(0, -(2*y-1)*joined.reference_margin)
        joined["current_nll"] = np.logaddexp(0, -(2*y-1)*joined.margin)
        pairs.append(joined)
    pairs = pd.concat(pairs, ignore_index=True)
    pairs.to_csv(output/"paired_clips.csv.gz", index=False)
    seed_rows, fold_rows, group_rows = [], [], []
    for (condition,reference,seed),g in pairs.groupby(["condition","reference","seed"]):
        seed_rows.append(dict(condition=condition,reference=reference,seed=seed,**events(g)))
    for (condition,reference,seed,fold),g in pairs.groupby(["condition","reference","seed","fold"]):
        fold_rows.append(dict(condition=condition,reference=reference,seed=seed,fold=fold,**events(g)))
    for (condition,reference,seed,fold,group),g in pairs.groupby(["condition","reference","seed","fold","group"]):
        group_rows.append(dict(condition=condition,reference=reference,seed=seed,fold=fold,group=group,**events(g)))
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(output/"paired_events_by_seed.csv",index=False)
    pd.DataFrame(fold_rows).to_csv(output/"paired_events_by_fold_seed.csv",index=False)
    pd.DataFrame(group_rows).to_csv(output/"paired_events_by_group_seed.csv",index=False)
    cols = [c for c in seeds if c not in ["condition","reference","seed"]]
    summary = seeds.groupby(["condition","reference"])[cols].agg(["mean","min","max","sum"])
    summary.columns = [f"{c}_{stat}" for c,stat in summary.columns]
    summary.to_csv(output/"paired_events_seed_summary.csv")
    consistency = pairs.groupby(["condition","reference","fold","clip","group","label"]).agg(
        seed_judgments=("seed","size"), corrected_seeds=("outcome",lambda s:s.eq("corrected").sum()),
        introduced_seeds=("outcome",lambda s:s.eq("introduced").sum()),
        both_wrong_seeds=("outcome",lambda s:s.eq("both_wrong").sum()))
    assert consistency.seed_judgments.eq(3).all()
    consistency.to_csv(output/"clip_seed_consistency.csv")
    consistency.reset_index().groupby(["condition","reference","label","corrected_seeds","introduced_seeds"]).size().rename(
        "unique_clips").to_csv(output/"clip_seed_consistency_counts.csv")
    return seeds


def opportunity_tables(predictions, repo, output):
    teacher = pd.read_csv(repo/"experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz")
    teacher = teacher[teacher.clip_fold.ge(0) & teacher.clip_fold.eq(teacher.fold)]
    assert len(teacher) == 924 and teacher["clip"].is_unique
    teacher = teacher[["fold","clip","raw"]].rename(columns={"raw":"teacher_margin"})
    ce = predictions[predictions.condition.eq("CE")][ID+["margin"]].rename(columns={"margin":"ce_margin"})
    parts = predictions[~predictions.condition.eq("CE")].merge(ce,on=ID,validate="many_to_one").merge(
        teacher,on=["fold","clip"],validate="many_to_one")
    rows=[]
    for (condition,seed),g in parts.groupby(["condition","seed"]):
        wrong = g.ce_margin.gt(0).ne(g.label)
        teacher_good = g.teacher_margin.gt(0).eq(g.label)
        confidence = expit(np.abs(g.ce_margin))
        for teacher_correct in (False,True):
            for lo,hi in [(.5,.75),(.75,.95),(.95,np.inf)]:
                sub=g[wrong & teacher_good.eq(teacher_correct) & confidence.ge(lo) & confidence.lt(hi)]
                recovered=int(sub.margin.gt(0).eq(sub.label).sum())
                rows.append(dict(condition=condition,seed=seed,teacher_correct=teacher_correct,
                                 ce_confidence_from=lo,ce_confidence_to=hi,opportunities=len(sub),
                                 recovered=recovered,rate=recovered/len(sub) if len(sub) else np.nan))
    pd.DataFrame(rows).to_csv(output/"ce_error_opportunities_by_seed.csv",index=False)


def bootstrap(predictions, canonical, output, draws, rng_seed):
    group_table = canonical[["group","fold"]].drop_duplicates().sort_values("group")
    group_ids = pd.Index(group_table.group)
    rng = np.random.default_rng(rng_seed)
    weights = np.zeros((draws,len(group_ids)), dtype=int)
    for _,part in group_table.groupby("fold"):
        ix=group_ids.get_indexer(part.group)
        weights[:,ix]=rng.multinomial(len(ix), np.ones(len(ix))/len(ix), draws)
    valid=np.ones(draws,dtype=bool)
    for _,part in canonical.groupby("fold"):
        for label in (0,1):
            count=part[part.label.eq(label)].groupby("group").size().reindex(group_ids,fill_value=0).to_numpy()
            valid &= weights@count > 0
    weights=np.vstack([np.ones(len(group_ids),dtype=int),weights[valid]])
    estimates={}
    for (condition,seed,fold),g in predictions.groupby(["condition","seed","fold"]):
        ids=pd.Index(sorted(g.group.unique()));gi=ids.get_indexer(g.group)
        w=weights[:,group_ids.get_indexer(ids)]
        y=g.label.to_numpy(dtype=int);margin=g.margin.to_numpy();pred=margin>0
        confusion=np.bincount(4*gi+2*y+pred,minlength=4*len(ids)).reshape(-1,4)
        tn,fp,fn,tp=(w@confusion).T;n=tn+fp+fn+tp
        nll=np.logaddexp(0,-(2*y-1)*margin)
        nll_group=np.bincount(gi,weights=nll,minlength=len(ids))
        high=np.abs(margin)>=LOG19
        high_counts=np.bincount(gi,weights=high,minlength=len(ids))
        high_wrong=np.bincount(gi,weights=high & (pred != y),minlength=len(ids))
        positives,negatives=margin[y==1],margin[y==0]
        pair_group=len(ids)*gi[y==1,None]+gi[y==0]
        wins=(positives[:,None]>negatives[None,:])+.5*(positives[:,None]==negatives[None,:])
        win_group=np.bincount(pair_group.ravel(),weights=wins.ravel(),minlength=len(ids)**2).reshape(len(ids),len(ids))
        auc=np.einsum("bi,ij,bj->b",w,win_group,w)/((tp+fn)*(tn+fp))
        values=dict(f1_percent=100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)),auc=auc,nll=w@nll_group/n,
                    accuracy_percent=100*(tp+tn)/n,recall0_percent=100*tn/(tn+fp),recall1_percent=100*tp/(tp+fn),
                    false_positive_rate_percent=100*fp/(tn+fp),false_negative_rate_percent=100*fn/(tp+fn),
                    high_conf_error_percent=100*(w@high_wrong)/n,high_conf_coverage_percent=100*(w@high_counts)/n)
        for metric,value in values.items():estimates.setdefault((condition,metric),[]).append(value)
    averages={key:np.mean(value,axis=0) for key,value in estimates.items()}
    results=[]
    for condition,reference in CONTRASTS:
        for metric in SCORE_METRICS:
            diff=averages[condition,metric]-averages[reference,metric]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            results.append(dict(condition=condition,reference=reference,metric=metric,delta=diff[0],
                                lower=lo,upper=hi,valid_resamples=len(weights)-1,
                                scope="fixed_models_fixed_train_estimated_scales_group_weights_shared_across_seeds"))
    result=pd.DataFrame(results);result.to_csv(output/"paired_group_intervals.csv",index=False)
    return result


def write_report(predictions, metadata, canonical, scales, args, target_sources):
    output=args.output
    predictions=add_posthoc(predictions,scales)
    assert predictions.groupby(["condition","seed"]).size().eq(924).all()
    assert predictions.groupby(["condition","seed"]).group.nunique().eq(80).all()
    predictions.to_csv(output/"predictions_fixed30.csv.gz",index=False)
    metadata.to_csv(output/"run_provenance.csv",index=False)
    checks=check_pairing(metadata);checks.to_csv(output/"pairing_checks.csv",index=False)
    folds=pd.DataFrame([dict(condition=c,seed=s,fold=f,**metric_values(g))
                        for (c,s,f),g in predictions.groupby(["condition","seed","fold"])])
    folds.to_csv(output/"metrics_by_fold_seed.csv",index=False)
    seed_scores=folds.groupby(["condition","seed"])[SCORE_METRICS].mean()
    seed_counts=folds.groupby(["condition","seed"])[COUNT_METRICS].sum()
    by_seed=seed_scores.join(seed_counts)
    by_seed["high_conf_error_rate_given_high"]=by_seed.high_conf_errors/by_seed.high_conf_predictions.replace(0,np.nan)
    by_seed.to_csv(output/"metrics_by_seed.csv")
    summary=by_seed.groupby("condition").agg(["mean","min","max"])
    summary.columns=[f"{metric}_{stat}" for metric,stat in summary.columns]
    summary.to_csv(output/"metrics_seed_summary.csv")
    differences=[]
    for condition,reference in CONTRASTS:
        for seed in SEEDS:
            a,b=by_seed.loc[condition,seed],by_seed.loc[reference,seed]
            differences.append(dict(condition=condition,reference=reference,seed=seed,
                                    **{f"delta_{metric}":a[metric]-b[metric] for metric in SCORE_METRICS+COUNT_METRICS}))
    pd.DataFrame(differences).to_csv(output/"differences_by_seed.csv",index=False)
    pair_events=paired_tables(predictions,output)
    opportunity_tables(predictions,args.repo,output)
    intervals=bootstrap(predictions,canonical,output,args.bootstrap_draws,args.bootstrap_seed)
    means=seed_scores.groupby("condition").mean()
    for row in intervals.itertuples():
        expected=means.loc[row.condition,row.metric]-means.loc[row.reference,row.metric]
        assert abs(row.delta-expected)<1e-9,(row.condition,row.reference,row.metric)
    post_diff=pd.DataFrame(differences).query("condition=='posthoc_C1' and reference=='C1'")
    assert post_diff[["delta_f1_percent","delta_auc","delta_errors","delta_false_positives","delta_false_negatives"]].abs().max().max()<1e-12
    scope=dict(training_conditions=CONDITIONS,analysis_conditions=ALL_CONDITIONS,seeds=SEEDS,folds=list(range(4)),
               training_runs=48,unique_development_clips=924,material_groups=80,judgments_per_condition=2772,
               epochs=30,evaluation_epochs=[30],validation_checkpoint_selection=False,student_parameters=19258,
               data_scope="fixed development only; no held-out or external evaluation",device="cpu",precision="float32",
               aggregation="equal folds within seed, then equal seeds; per-seed confusion/event counts sum the four folds",
               auc="within each fold/seed using signed logits; never pooled across models or fold-specific scales",
               high_confidence="abs(student margin)>=log(19), equivalent to max class probability>=.95",
               posthoc="positive fold scale applied after C1 inference, no weights/threshold/within-fold ranks changed",
               bootstrap=dict(draws=args.bootstrap_draws,seed=args.bootstrap_seed,valid_draws=int(intervals.valid_resamples.iloc[0]),
                              unit="material group within original fold; identical multiplicity for all seeds and conditions",
                              limitation="conditional on trained networks and train-estimated scale; no retraining or seed-population uncertainty"),
               teacher_sources=target_sources,scale_source=dict(path=str(args.scales),sha256=sha(args.scales)),
               residual_interpretation="C01-minus-scaled_C1 includes score spacing, offsets, ranks and signs; not a pure rank effect",
               training_source_hashes=sorted(metadata.extension_source.unique()),script_sha256=sha(Path(__file__)))
    (output/"scope.json").write_text(json.dumps(scope,ensure_ascii=False,indent=2)+"\n")
    rows=[]
    for condition in ALL_CONDITIONS:
        sub=by_seed.loc[condition]
        rows.append(f"| {condition} | {sub.f1_percent.mean():.3f} [{sub.f1_percent.min():.3f}, {sub.f1_percent.max():.3f}] | "
                    f"{sub.auc.mean():.5f} | {sub.nll.mean():.5f} | {sub.false_positives.mean():.2f} | "
                    f"{sub.false_negatives.mean():.2f} | {sub.high_conf_errors.mean():.2f} / {sub.high_conf_predictions.mean():.2f} |")
    interval_lookup=intervals.set_index(["condition","reference","metric"]).sort_index()
    event_means=pair_events.groupby(["condition","reference"]).mean(numeric_only=True)
    contrast_rows=[]
    key_contrasts=[("scaled_C1","C1"),("C01","scaled_C1"),("C01","C1"),
                   ("C1","CE"),("scaled_C1","CE"),("C01","CE"),("posthoc_C1","C1")]
    for condition,reference in key_contrasts:
        f1=interval_lookup.loc[condition,reference,"f1_percent"]
        nll=interval_lookup.loc[condition,reference,"nll"]
        e=event_means.loc[condition,reference]
        contrast_rows.append(f"| {condition} − {reference} | {f1.delta:+.3f} [{f1.lower:+.3f}, {f1.upper:+.3f}] | "
                             f"{nll.delta:+.5f} [{nll.lower:+.5f}, {nll.upper:+.5f}] | "
                             f"{e.corrected_FP:.2f} / {e.introduced_FP:.2f} | "
                             f"{e.corrected_FN:.2f} / {e.introduced_FN:.2f} | {e.net_correct:+.2f} |")
    seed_rows=[]
    for condition,reference in key_contrasts[:2]:
        for seed in SEEDS:
            a,b=by_seed.loc[condition,seed],by_seed.loc[reference,seed]
            e=pair_events[(pair_events.condition==condition)&(pair_events.reference==reference)&(pair_events.seed==seed)].iloc[0]
            seed_rows.append(f"| {condition} − {reference} | {seed} | {a.f1_percent-b.f1_percent:+.3f} | "
                             f"{a.nll-b.nll:+.5f} | {e.corrected_FP} / {e.introduced_FP} | "
                             f"{e.corrected_FN} / {e.introduced_FN} | {e.net_correct:+d} |")
    text="""# 三种子固定30轮：教师整体尺度与片别目标残余

48个学生全部完成并通过输入、分组、目标、初始化、随机流、结构与结果核对。每个条件4fold×3seed，均训练30轮且仅评价30轮，无验证选轮。posthoc_C1只缩放已有C1学生输出，不新增模型。

| 条件 | macro-F1均值 [seed范围] (%) | AUC | NLL | 每seed平均FP | 每seed平均FN | 每seed高置信错误 / 高置信预测 |
|---|---:|---:|---:|---:|---:|---:|
"""+"\n".join(rows)+"""

指标先逐fold计算，再平均fold和seed；计数先跨fold求每seed合计，再平均三个seed。每个条件有924条不同短片、来自80个素材组的三次模型判断，不能把2772次判断当作独立视频。每seed分数、范围、逐片得失和共同素材组条件区间全部另存CSV。

主要训练比较是scaled_C1−C1与C01−scaled_C1。后者检验超出一个正比例尺度的目标残余；它不单独识别排名、间距、偏置或标签符号哪个因素产生作用。posthoc缩放保持逐fold AUC和全部判决，不能与训练期整体缩放混为同一种干预。

高置信错误使用abs(margin)>=log(19)，同时报告高置信预测总数和覆盖率。它的下降可以来自错误预测变软，并不一定来自FP/FN被修复。AUC用margin排序，避免sigmoid饱和并列；不能跨fold合并后另算AUC。

组重抽在原fold内部进行，同素材组所有seed/方法共用multiplicity。区间固定模型和训练估计尺度，不包含重训或种子总体不确定性。每seed效应方向请结合differences_by_seed.csv单独判断。

## 主要配对比较

下表区间为95%共同素材组条件区间；F1差使用百分点，NLL差越低越好。FP是非暴力片误报，FN是暴力片漏报。纠正与新增数为每seed在924条开发片上计数后再取三seed均值；正的净纠正表示少判错。

| 当前 − 参照 | ΔF1 [条件区间] | ΔNLL [条件区间] | 纠正FP / 新增FP | 纠正FN / 新增FN | 净纠正 |
|---|---:|---:|---:|---:|---:|
"""+"\n".join(contrast_rows)+"""

## 两个主要训练对比的种子方向

| 当前 − 参照 | seed | ΔF1 (点) | ΔNLL | 纠正FP / 新增FP | 纠正FN / 新增FN | 净纠正 |
|---|---:|---:|---:|---:|---:|---:|
"""+"\n".join(seed_rows)+"""

## 文件

- metrics_by_fold_seed.csv / metrics_by_seed.csv / metrics_seed_summary.csv：所有主指标、错误及高置信数。
- differences_by_seed.csv / paired_group_intervals.csv：预定比较的每seed差异和条件区间。
- paired_clips.csv.gz：每次逐片配对，保留类别、margin、概率与改判方向。
- paired_events_by_seed.csv / paired_events_by_fold_seed.csv：FP/FN修复与新增，及高置信错片的去向。
- clip_seed_consistency.csv：每条片在三seed中纠正/新增的次数。
- ce_error_opportunities_by_seed.csv：教师正确性和CE置信度分层。
- predictions_fixed30.csv.gz / run_provenance.csv / pairing_checks.csv / scope.json：复算输入和范围。
"""
    valid_draws=int(intervals.valid_resamples.iloc[0])
    text+=f"\n区间计算预抽{args.bootstrap_draws}次，有效{valid_draws}次。剔除的{args.bootstrap_draws-valid_draws}次在至少一个fold缺少某个真实类别，无法计算该fold AUC；所有指标统一使用有效重抽。\n"
    (output/"README.md").write_text(text,encoding="utf-8")
    print(by_seed.round(5).to_string())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--runs-root",required=True,type=Path)
    parser.add_argument("--scales",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--stage",choices=["inventory","report"],default="inventory")
    parser.add_argument("--bootstrap-draws",type=int,default=2000)
    parser.add_argument("--bootstrap-seed",type=int,default=1121206)
    args=parser.parse_args()
    if args.bootstrap_draws < 1:parser.error("--bootstrap-draws must be positive")
    args.repo=args.repo.resolve();args.runs_root=args.runs_root.resolve();args.scales=args.scales.resolve();args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    canonical=pd.read_csv(args.repo/"experiments/video_kd_pilot/grouped_v2/manifest.csv")
    canonical=canonical[canonical.dataset.eq("rlvs_full") & canonical.fold.ge(0)]
    assert len(canonical)==924 and canonical.group.nunique()==80 and canonical["clip"].is_unique
    assert canonical.groupby("group").fold.nunique().eq(1).all()
    scale_table=pd.read_csv(args.scales)
    assert len(scale_table)==4 and set(scale_table.fold)=={0,1,2,3} and scale_table.scale.gt(0).all()
    scales=scale_table.set_index("fold").scale
    expected_targets,target_sources=target_hashes(args.repo,args.scales,canonical)
    source_hash={"canonical":sha(args.repo/"experiments/video_kd_pilot/train.py"),
                 "extension":sha(args.repo/"experiments/video_kd_pilot/cloud_followup_20261206/training_extension/fixed_student_kd.py")}
    state_schema=canonical_state_schema(args.repo)
    required=["config.json","done.json","membership.csv","validation_predictions.csv.gz","development.csv","curves.csv","best.pt","epoch_30.pt","last.pt"]
    inventory,meta,parts=[],[],[]
    for condition in CONDITIONS:
        for fold in range(4):
            for seed in SEEDS:
                folder=args.runs_root/f"fold{fold}_{condition}_seed{seed}"
                missing=[name for name in required if not (folder/name).is_file()]
                item=dict(condition=condition,fold=fold,seed=seed,folder=str(folder),complete=not missing,missing=";".join(missing))
                if not missing:
                    try:
                        record,pred=validate_run(folder,condition,fold,seed,canonical,expected_targets,source_hash,state_schema)
                    except Exception as exc:
                        raise AssertionError(f"Run validation failed: {folder}") from exc
                    meta.append(record);parts.append(pred);item["validated"]=True
                inventory.append(item)
    pd.DataFrame(inventory).to_csv(args.output/"inventory.csv",index=False)
    metadata=pd.DataFrame(meta)
    if len(metadata):check_pairing(metadata).to_csv(args.output/"pairing_checks.csv",index=False)
    status=dict(complete=len(meta),required=48,stage=args.stage,report_written=False,
                missing=[{key:item[key] for key in ["condition","fold","seed"]} for item in inventory if not item["complete"]])
    if args.stage=="report" and len(meta)==48:
        write_report(pd.concat(parts,ignore_index=True),metadata,canonical,scales,args,target_sources)
        status["report_written"]=True
    (args.output/"completion.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps({key:value for key,value in status.items() if key!="missing"} | {"missing_count":len(status["missing"])}))
    if args.stage=="report" and len(meta)!=48:
        raise SystemExit(f"Refusing incomplete report: {len(meta)}/48 runs complete and validated")


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):main()
