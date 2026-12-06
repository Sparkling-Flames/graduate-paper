"""Validate and aggregate the paired CPU development-only student experiments.

Default: validate completed runs and report inventory only. --stage weights/all
produces tables only after every required run in that stage is complete.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
CLOUD = HERE.parent
REPO = CLOUD.parent if (CLOUD.parent/"experiments/video_kd_pilot").is_dir() else CLOUD.parent/"graduate-paper"
OUTPUT = HERE
GRID = [5, 10, 15, 20, 30, 45, 60]
SEED = 20261121
WEIGHT_METHODS = ["CE", "C1_lambda0.1", "C1_lambda0.25", "C1_lambda0.5"]
INTERVENTIONS = ["C01_lambda05", "centered_feature_beta1"]
METRICS = ["f1_percent", "auc", "nll", "accuracy_percent", "recall0_percent", "recall1_percent"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_table(frame):
    def render(value):
        return f"{value:.4f}" if isinstance(value,(float,np.floating)) else str(value)
    lines=["| "+" | ".join(map(str,frame.columns))+" |",
           "| "+" | ".join(["---"]*len(frame.columns))+" |"]
    lines.extend("| "+" | ".join(render(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None))
    return "\n".join(lines)


def method_name(family, folder, identity):
    cfg = identity["config"]
    if family == "weight_grid":
        lam = float(cfg["logit_weight"])
        assert lam in [0., .1, .25, .5]
        assert cfg["feature_weight"] == 0 and np.isclose(cfg["ce_weight"], 1-lam)
        return "CE" if lam == 0 else f"C1_lambda{lam:g}"
    matches = [name for name in INTERVENTIONS if name in folder.name]
    assert len(matches) == 1, f"Unrecognized intervention directory: {folder}"
    name = matches[0]
    if name == "C01_lambda05":
        assert cfg["ce_weight"] == .5 and cfg["logit_weight"] == .5 and cfg["feature_weight"] == 0
    else:
        assert cfg["ce_weight"] == 1 and cfg["logit_weight"] == 0 and cfg["feature_weight"] == 1
    return name


def calculate_metrics(g):
    y = g.label.to_numpy()
    p = g.p.to_numpy()
    pred = p > .5
    margin = g.logit1.to_numpy()-g.logit0.to_numpy()
    return dict(f1_percent=100*f1_score(y,pred,average="macro"),
                auc=roc_auc_score(y,p), nll=float(np.logaddexp(0,-(2*y-1)*margin).mean()),
                accuracy_percent=100*float((pred==y).mean()),
                recall0_percent=100*float((~pred[y==0]).mean()),
                recall1_percent=100*float(pred[y==1].mean()))


def validate_run(folder, family, identity, canonical):
    done = read_json(folder/"done.json")
    cfg = identity["config"]
    fold = int(identity["provenance"]["fold"])
    name = method_name(family,folder,identity)
    assert fold in range(4) and identity["seed"] == done["seed"] == SEED
    assert identity["student_parameters"] == done["parameters"] == 19258
    assert done["epochs"] == cfg["epochs"] == 60
    assert cfg["selection_epochs"] == GRID and cfg["temperature"] == 2
    assert cfg["batch_size"] == 32 and cfg["learning_rate"] == .001 and cfg["weight_decay"] == .0001
    assert cfg["kd_until_epoch"] is None
    assert cfg["refresh_bn"] and done["selection_refresh_bn"]
    assert identity["device"] == done["device"] == "cpu" and not done["bf16"]
    assert not identity["provenance"]["held_out_pixels_read"]
    assert not identity["provenance"]["input_matching_performed"]
    expected_projection = 16384 if name == "centered_feature_beta1" else 0
    assert done["projection_parameters"] == expected_projection

    membership = pd.read_csv(folder/"membership.csv")
    assert len(membership) == 924 and membership["clip"].is_unique
    assert membership.group.nunique() == 80 and set(membership.fold) == {0,1,2,3}
    columns = ["clip", "index", "label", "group", "fold"]
    left = membership[columns].sort_values("clip").reset_index(drop=True)
    right = canonical[columns].sort_values("clip").reset_index(drop=True)
    pd.testing.assert_frame_equal(left,right,check_dtype=False)
    assert membership.groupby("group").role.nunique().eq(1).all()
    assert (membership.role.eq("val") == membership.fold.eq(fold)).all()
    assert set(membership.role) == {"train","val"}
    train = membership[membership.role.eq("train")]
    val = membership[membership.role.eq("val")]
    assert set(train.group).isdisjoint(val.group)
    assert done["train_clips"] == len(train) and done["val_clips"] == len(val)

    predictions = pd.read_csv(folder/"validation_predictions.csv.gz")
    assert set(predictions.epoch) == set(GRID)
    assert len(predictions) == len(val)*len(GRID)
    assert predictions.groupby(["epoch","clip"]).size().eq(1).all()
    assert predictions.fold.eq(fold).all() and predictions.seed.eq(SEED).all()
    assert np.isfinite(predictions[["p","logit0","logit1"]]).all().all()
    assert predictions.p.between(0,1).all()
    assert np.allclose(predictions.p,expit(predictions.logit1-predictions.logit0),atol=2e-7,rtol=2e-7)
    actual = predictions[columns].drop_duplicates().sort_values("clip").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,val[columns].sort_values("clip").reset_index(drop=True),check_dtype=False)

    development = pd.read_csv(folder/"development.csv")
    assert development.epoch.tolist() == GRID and development.refresh_bn.all()
    scores = []
    for epoch,g in predictions.groupby("epoch"):
        metrics = calculate_metrics(g)
        saved = development[development.epoch.eq(epoch)].iloc[0]
        assert abs(metrics["f1_percent"]/100-saved.val_f1) < 1e-10
        assert abs(metrics["auc"]-saved.val_auc) < 1e-10
        assert abs(metrics["nll"]-saved.val_nll) < 2e-6
        scores.append(dict(method=name,fold=fold,seed=SEED,epoch=epoch,**metrics))
    selected = int(development.sort_values(["val_f1","val_nll","epoch"],ascending=[False,True,True]).iloc[0].epoch)
    assert selected == done["selected_epoch"]
    chosen = development[development.epoch.eq(selected)].iloc[0]
    assert abs(done["val_f1"]-chosen.val_f1) < 1e-12
    assert abs(done["val_nll"]-chosen.val_nll) < 1e-12
    curves = pd.read_csv(folder/"curves.csv")
    assert curves.epoch.tolist() == list(range(1,61))
    for checkpoint in ["best.pt","epoch_30.pt"]:
        state = torch.load(folder/checkpoint,map_location="cpu",weights_only=True)
        actual_parameters = sum(t.numel() for k,t in state.items() if k.endswith((".weight",".bias")))
        assert actual_parameters == 19258
    if expected_projection:
        projection = torch.load(folder/"best_projection.pt",map_location="cpu",weights_only=True)
        assert sum(t.numel() for t in projection.values()) == expected_projection

    provenance = dict(method=name,fold=fold,seed=SEED,folder=str(folder),
                      parameters=actual_parameters,training_projection_parameters=expected_projection,
                      selected_epoch=selected,train_clips=len(train),val_clips=len(val),
                      initial_state=done["initial_state_sha256"],batch_stream=done["batch_stream_sha256"],
                      membership_id=identity["provenance"]["membership_sha256"],
                      canonical_source=identity["canonical_train_sha256"],extension_source=identity["extension_sha256"],
                      pytorch=done["pytorch"],threads=done["threads"],
                      **{k:identity["inputs_sha256"][k] for k in ["train_x","train_y","val_x","val_y"]},
                      ce_weight=cfg["ce_weight"],logit_weight=cfg["logit_weight"],feature_weight=cfg["feature_weight"],
                      teacher_logits_path=identity["provenance"]["teacher_logits_path"],
                      teacher_features_path=identity["provenance"]["teacher_features_path"])
    predictions["method"] = name
    return provenance,predictions,pd.DataFrame(scores)


def discover(canonical):
    records, runs, exclusions = [], [], []
    required_files = ["done.json","membership.csv","validation_predictions.csv.gz", "development.csv","curves.csv","best.pt","epoch_30.pt"]
    for family in ["weight_grid","intervention_grid"]:
        root = CLOUD/family
        for path in sorted(root.glob("*/config.json")):
            identity = read_json(path)
            folder = path.parent
            cfg = identity["config"]
            if cfg["epochs"] != 60 or cfg["selection_epochs"] != GRID:
                exclusions.append(dict(folder=str(folder),reason="Not the 60-epoch, seven-checkpoint protocol; excluded"))
                continue
            name = method_name(family,folder,identity)
            fold = int(identity["provenance"]["fold"])
            complete = all((folder/n).is_file() for n in required_files)
            record = dict(method=name,fold=fold,seed=identity["seed"],family=family,
                          folder=str(folder),complete=complete,validated=False)
            if complete:
                validated = validate_run(folder,family,identity,canonical)
                record["validated"] = True
                runs.append(validated)
            else:
                record["missing_artifacts"] = ";".join(n for n in required_files if not (folder/n).is_file())
            records.append(record)
    return pd.DataFrame(records),runs,pd.DataFrame(exclusions,columns=["folder","reason"])


def validate_pairing(provenance):
    keys = ["initial_state","batch_stream","membership_id","canonical_source","extension_source",
            "train_x","train_y","val_x","val_y","pytorch","threads"]
    records=[]
    for (fold,seed),g in provenance.groupby(["fold","seed"]):
        for key in keys:
            assert g[key].nunique(dropna=False) == 1, (fold,seed,key,g[["method",key]].to_dict("records"))
        records.append(dict(fold=fold,seed=seed,methods=len(g),initialization_identical=True,
                            batch_and_flip_stream_identical=True,input_and_membership_identical=True,
                            implementation_and_runtime_identical=True,student_parameters=19258))
    return pd.DataFrame(records)


def paired_events(g, reference):
    y = g.label.to_numpy()
    pred = g.p.to_numpy()>.5
    baseline = g.reference_p.to_numpy()>.5
    correct, base_correct = pred==y,baseline==y
    high_conf_wrong = (np.maximum(g.reference_p,1-g.reference_p).to_numpy()>=.95)&~base_correct
    teacher_correct = g.teacher_margin.to_numpy()>0
    teacher_correct = teacher_correct==y
    return dict(reference=reference,clips=len(g),corrected=int((~base_correct&correct).sum()),
                introduced=int((base_correct&~correct).sum()),net_correct=int(correct.sum()-base_correct.sum()),
                reference_wrong=int((~base_correct).sum()),reference_right=int(base_correct.sum()),
                high_conf_reference_wrong=int(high_conf_wrong.sum()),
                high_conf_wrong_corrected=int((high_conf_wrong&correct).sum()),
                high_conf_wrong_teacher_correct=int((high_conf_wrong&teacher_correct).sum()),
                high_conf_wrong_teacher_correct_recovered=int((high_conf_wrong&teacher_correct&correct).sum()))


def report_pairs(predictions, output):
    fold_events,group_events=[],[]
    for reference in ["CE","C1_lambda0.5"]:
        ref = predictions[predictions.method.eq(reference)][["rule","fold","seed","clip","p"]].rename(columns={"p":"reference_p"})
        pairs = predictions[~predictions.method.eq(reference)].merge(ref,on=["rule","fold","seed","clip"],validate="many_to_one")
        for (rule,method,fold,seed),g in pairs.groupby(["rule","method","fold","seed"]):
            fold_events.append(dict(rule=rule,method=method,fold=fold,seed=seed,**paired_events(g,reference)))
        for (rule,method,fold,group,label),g in pairs.groupby(["rule","method","fold","group","label"]):
            group_events.append(dict(rule=rule,method=method,fold=fold,group=group,label=label,**paired_events(g,reference)))
    folds=pd.DataFrame(fold_events)
    groups=pd.DataFrame(group_events)
    folds.to_csv(output/"paired_error_counts_by_fold.csv",index=False)
    count_cols=[c for c in folds.columns if c not in ["rule","method","fold","seed","reference"]]
    pooled=folds.groupby(["rule","method","reference"])[count_cols].sum()
    pooled["correction_rate"]=pooled.corrected/pooled.reference_wrong.replace(0,np.nan)
    pooled["break_rate"]=pooled.introduced/pooled.reference_right.replace(0,np.nan)
    pooled["high_conf_wrong_correction_rate"]=pooled.high_conf_wrong_corrected/pooled.high_conf_reference_wrong.replace(0,np.nan)
    pooled.to_csv(output/"paired_error_counts.csv")
    groups["net_accuracy_pp"] = 100*groups.net_correct/groups.clips
    groups.to_csv(output/"group_effects.csv",index=False)
    concentrated=[]
    for (rule,method,reference),g in groups.groupby(["rule","method","reference"]):
        ratio=lambda n,d:float(n/d) if d else np.nan
        concentrated.append(dict(rule=rule,method=method,reference=reference,
                                  positive_groups=int(g.net_correct.gt(0).sum()),
                                  zero_groups=int(g.net_correct.eq(0).sum()),
                                  negative_groups=int(g.net_correct.lt(0).sum()),
                                  corrected=int(g.corrected.sum()),introduced=int(g.introduced.sum()),
                                  net_correct=int(g.net_correct.sum()),
                                  top5_corrected_share=ratio(g.corrected.nlargest(5).sum(),g.corrected.sum()),
                                  top5_introduced_share=ratio(g.introduced.nlargest(5).sum(),g.introduced.sum()),
                                  absolute_group_net_total=int(g.net_correct.abs().sum())))
    pd.DataFrame(concentrated).to_csv(output/"group_concentration.csv",index=False)
    return pooled.reset_index()


def conditional_bootstrap(predictions, canonical, output):
    group_table=canonical[["group","fold"]].drop_duplicates().sort_values("group")
    group_ids=pd.Index(group_table.group)
    rng=np.random.default_rng(1121213)
    weights=np.zeros((2000,len(group_ids)),dtype=int)
    for _,g in group_table.groupby("fold"):
        ix=group_ids.get_indexer(g.group)
        weights[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),2000)
    valid=np.ones(len(weights),dtype=bool)
    for _,g in canonical.groupby("fold"):
        for label in (0,1):
            c=g[g.label.eq(label)].groupby("group").size().reindex(group_ids,fill_value=0).to_numpy()
            valid &= weights@c>0
    weights=np.vstack([np.ones(len(group_ids),dtype=int),weights[valid]])
    estimates={}
    for (rule,method,fold),g in predictions.groupby(["rule","method","fold"]):
        ids=pd.Index(sorted(g.group.unique()))
        gi=ids.get_indexer(g.group)
        w=weights[:,group_ids.get_indexer(ids)]
        y=g.label.to_numpy();p=g.p.to_numpy();pred=p>.5
        confusion=np.bincount(4*gi+2*y+pred,minlength=4*len(ids)).reshape(-1,4)
        tn,fp,fn,tp=(w@confusion).T
        n=tn+fp+fn+tp
        nll=np.logaddexp(0,-(2*y-1)*(g.logit1.to_numpy()-g.logit0.to_numpy()))
        nll_group=np.bincount(gi,weights=nll,minlength=len(ids))
        pos,neg=p[y==1],p[y==0]
        pair_group=len(ids)*gi[y==1,None]+gi[y==0]
        wins=(pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])
        win_group=np.bincount(pair_group.ravel(),weights=wins.ravel(),minlength=len(ids)**2).reshape(len(ids),len(ids))
        auc=np.einsum("bi,ij,bj->b",w,win_group,w)/((tp+fn)*(tn+fp))
        values={"f1_percent":100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)),
                "auc":auc,"nll":w@nll_group/n,"accuracy_percent":100*(tp+tn)/n,
                "recall0_percent":100*tn/(tn+fp),"recall1_percent":100*tp/(tp+fn)}
        for metric,value in values.items():
            estimates.setdefault((rule,method,metric),[]).append(value)
    averages={key:np.mean(values,axis=0) for key,values in estimates.items()}
    records=[]
    for (rule,method,metric),values in averages.items():
        for reference in ["CE","C1_lambda0.5"]:
            if method==reference:continue
            delta=values-averages[rule,reference,metric]
            lo,hi=np.quantile(delta[1:],[.025,.975])
            records.append(dict(rule=rule,method=method,reference=reference,metric=metric,
                                delta=delta[0],lower=lo,upper=hi,valid_resamples=len(weights)-1,
                                scope="fixed_trained_models_and_fixed_checkpoint_selection"))
    result=pd.DataFrame(records)
    result.to_csv(output/"paired_intervals.csv",index=False)
    return result


def write_results(runs, canonical, stage):
    methods=WEIGHT_METHODS+(INTERVENTIONS if stage=="all" else [])
    included=[r for r in runs if r[0]["method"] in methods]
    provenance=pd.DataFrame([r[0] for r in included])
    pairing=validate_pairing(provenance)
    output=OUTPUT/stage
    output.mkdir(exist_ok=True)
    provenance.to_csv(output/"run_provenance.csv",index=False)
    pairing.to_csv(output/"pairing_checks.csv",index=False)
    all_epochs=pd.concat([r[2] for r in included],ignore_index=True)
    all_epochs.to_csv(output/"all_checkpoint_metrics.csv",index=False)
    predictions=[]
    for meta,pred,_ in included:
        for rule,epoch in [("fixed30",30),("selected",meta["selected_epoch"])]:
            predictions.append(pred[pred.epoch.eq(epoch)].assign(rule=rule))
    predictions=pd.concat(predictions,ignore_index=True)
    assert predictions.groupby(["rule","method"]).size().eq(924).all()
    assert predictions.groupby(["rule","method"]).group.nunique().eq(80).all()
    teacher=pd.read_csv(REPO/"experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz")
    teacher=teacher[teacher.clip_fold.ge(0)&teacher.clip_fold.eq(teacher.fold)]
    assert len(teacher)==924 and teacher["clip"].is_unique
    predictions=predictions.merge(teacher[["clip","fold","raw"]].rename(columns={"raw":"teacher_margin"}),on=["clip","fold"],validate="many_to_one")
    predictions.to_csv(output/"analysis_predictions.csv.gz",index=False)
    rows=[]
    for (rule,method,fold,seed),g in predictions.groupby(["rule","method","fold","seed"]):
        rows.append(dict(rule=rule,method=method,fold=fold,seed=seed,epoch=int(g.epoch.iloc[0]),
                         clips=len(g),groups=g.group.nunique(),**calculate_metrics(g)))
    folds=pd.DataFrame(rows)
    folds.to_csv(output/"fold_metrics.csv",index=False)
    differences=[]
    for reference in ["CE","C1_lambda0.5"]:
        ref=folds[folds.method.eq(reference)][["rule","fold","seed","epoch",*METRICS]]
        ref=ref.rename(columns={c:f"reference_{c}" for c in ["epoch",*METRICS]})
        paired=folds[~folds.method.eq(reference)].merge(ref,on=["rule","fold","seed"],validate="many_to_one")
        for row in paired.itertuples():
            values=dict(rule=row.rule,method=row.method,reference=reference,fold=row.fold,seed=row.seed,
                        epoch=row.epoch,reference_epoch=row.reference_epoch)
            for metric in METRICS:
                name="delta_"+metric.replace("_percent","_pp")
                values[name]=getattr(row,metric)-getattr(row,f"reference_{metric}")
            differences.append(values)
    pd.DataFrame(differences).to_csv(output/"fold_differences.csv",index=False)
    means=folds.groupby(["rule","method"])[METRICS].mean()
    means.to_csv(output/"mean_metrics.csv")
    means.join(folds.groupby(["rule","method"])[METRICS].std().add_suffix("_fold_sd")).to_csv(output/"mean_and_fold_sd.csv")
    events=report_pairs(predictions,output)
    intervals=conditional_bootstrap(predictions,canonical,output)
    for row in intervals.itertuples():
        expected=means.loc[row.rule,row.method][row.metric]-means.loc[row.rule,row.reference][row.metric]
        assert abs(row.delta-expected)<1e-9
    scope=dict(stage=stage,methods=methods,completed_runs=len(included),development_clips=924,material_groups=80,
               seeds=[SEED],student_parameters=19258,training_projection_parameters={name:int(provenance[provenance.method.eq(name)].training_projection_parameters.iloc[0]) for name in methods},
               device="cpu",dtype="float32",epochs=60,selection_epochs=GRID,
               training_view_batchnorm_reestimated=True,held_out_or_external_evaluation=False,
               integration_runs_included=False,metrics="F1/accuracy/recalls in percent; AUC and NLL unscaled; means are equal-weight outer-fold means",
               checkpoint_archive="best.pt and epoch_30.pt required; all seven checkpoints' predictions retained; other epoch weights/last.pt are not required or claimed archived",
               feature_projection_archive="best_projection.pt and last_projection.pt are separate training-only artifacts",
               bootstrap="2000 paired material-group draws within the original folds; exclude draws missing a true class in any fold; fixed models and fixed selected checkpoints",
               selected_warning="The same development labels choose checkpoints and report selected metrics; not unbiased held-out performance",
               interpretation="single-seed exploratory paired CPU experiment; cannot establish seed robustness or replace the archived GPU results",
               teacher_opportunity_reference="archived C=1 teacher, fixed across all methods for comparable diagnostic denominators")
    (output/"scope.json").write_text(json.dumps(scope,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    table=markdown_table(means.reset_index())
    counts=markdown_table(events[events.reference.eq("CE")][["rule","method","corrected","introduced","net_correct","high_conf_reference_wrong","high_conf_wrong_corrected"]])
    text=f"""# CPU配对开发实验：{stage}

本表纳入{len(included)}个完整60轮运行。学生推理模型均为19,258参数，四折、一个种子{SEED}。所有指标来自924条开发片、80个素材组；未纳入1轮集成检查、209条内部留出或外库评价。

## 四折等权指标

{table}

## 相对CPU CE的判断变化

{counts}

每条开发片在每种方法下只由对应外层验证模型预测一次，因此本表计数合计924次判断。高置信错误指相应参照模型 `max(p,1-p)>=0.95` 且判错。另一个参照C1 λ=0.5的完整对照在CSV中。教师可纠正子集统一以既有C=1教师判决定义，避免不同干预改变分母。

## 解释边界

- `fixed30`统一第30轮；`selected`各运行在同七个候选轮次按验证F1、NLL、较早轮次依次选轮。后者既用于选择又用于报告，因此是开发选模成绩，不是无偏测试成绩。
- 这是单种子的探索性筛查。四折不是四个独立种子；组重抽区间不包含重新训练、随机种子或重新选轮的不确定性。
- 所有比较使用本轮同CPU、float32的CE及λ=0.5锚点，不能把不同运行环境产生的差异归因于干预。
- 主均值按外层折等权，不是把924条预测合并后另算一个F1。纠错数量则跨折相加。`mean_and_fold_sd.csv`中的标准差描述四折差异，不是重复训练不确定性。
- `paired_intervals.csv`使用折内素材组配对重抽，固定网络与已选轮次；F1、accuracy、recall差值单位为百分点，NLL差值负数表示改善。
- 特征干预的32→512投影有16,384个训练参数，已单独记录；投影不进入部署学生，不能隐藏训练成本，也不能误计为学生推理参数。
- 交付的模型权重口径为每个运行的 `best.pt` 与 `epoch_30.pt`，保留全部七个预定检查点的逐片预测。特征实验另保留best/last投影权重。不声称全部七个轮次的学生权重或 `last.pt` 已归档；如需重训，使用新输出目录。
- 组集中度按原始计数描述，组大小不同。不要据此事后删除净恶化组或选择性汇报正例。

## 复算

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 --output /tmp/kd_recomputed --stage all
```

输入检查、每轮指标、逐片输出、配对错误数、素材组效应和条件区间均已保存。完整性与配对核验见 `run_provenance.csv`、`pairing_checks.csv` 和 `scope.json`。
"""
    (output/"README.md").write_text(text,encoding="utf-8")
    print(means.round(5).to_string())


def main():
    global REPO, CLOUD, OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["inventory","weights","all"],default="inventory")
    parser.add_argument("--repo",type=Path,default=REPO,help="Repository containing the frozen development manifest and archived C=1 teacher")
    parser.add_argument("--cloud-root",type=Path,default=CLOUD,help="Directory containing weight_grid and intervention_grid")
    parser.add_argument("--output",type=Path,default=OUTPUT,help="Analysis output root; completed stages are written to its weights/ or all/ subdirectory")
    args=parser.parse_args()
    REPO=args.repo.resolve()
    CLOUD=args.cloud_root.resolve()
    OUTPUT=args.output.resolve()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    canonical=pd.read_csv(REPO/"experiments/video_kd_pilot/grouped_v2/manifest.csv").query("dataset=='rlvs_full' and fold>=0")
    assert len(canonical)==924 and canonical.group.nunique()==80
    inventory,runs,excluded=discover(canonical)
    inventory.to_csv(OUTPUT/"inventory.csv",index=False)
    excluded.to_csv(OUTPUT/"excluded_runs.csv",index=False)
    if runs:
        validate_pairing(pd.DataFrame([r[0] for r in runs]))
    completed={(r[0]["method"],r[0]["fold"]) for r in runs}
    assert len(completed)==len(runs),"More than one run has the same method/fold"
    missing={stage:[dict(method=m,fold=f) for m in WEIGHT_METHODS+(INTERVENTIONS if stage=="all" else [])
                    for f in range(4) if (m,f) not in completed] for stage in ["weights","all"]}
    status=dict(completed_runs=len(runs),required_weights=16,required_all=24,
                missing=missing,results_written=False,
                searched_roots=[str(CLOUD/"weight_grid"),str(CLOUD/"intervention_grid")],
                integration_directory_not_traversed=True)
    if args.stage=="inventory":
        print(json.dumps(status,ensure_ascii=False,indent=2))
    elif missing[args.stage]:
        print(json.dumps(dict(status= "waiting_for_complete_stage",stage=args.stage,missing=missing[args.stage]),ensure_ascii=False,indent=2))
    else:
        write_results(runs,canonical,args.stage)
        status["results_written"]=True
        status["output_stage"]=args.stage
    (OUTPUT/"completion.json").write_text(json.dumps(status,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
