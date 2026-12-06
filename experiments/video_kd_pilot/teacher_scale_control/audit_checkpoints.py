"""Verify fixed-30 selected checkpoints and compare the old 30-epoch prefix.

No training, selection, projection, or BN refresh. New best.pt already contains
the train-only BN statistics used for the saved epoch-30 prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


CONDITIONS = ("CE", "C1", "scaled_C1", "C01")
SEEDS = (20261121, 20261122, 20261123)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def f1(labels, prediction):
    cm = np.bincount(2*labels+prediction.astype(int), minlength=4).reshape(2, 2)
    return float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1), 1)))


def batch_stream_hashes(seed, clips, epochs):
    """Regenerate the trainer's batch/flip stream, without executing any model."""
    rng = np.random.default_rng(seed + 10000)
    digest = hashlib.sha256()
    hashes = {}
    for epoch in range(1, epochs + 1):
        digest.update(rng.permutation(clips).tobytes())
        digest.update((rng.random(clips) < .5).tobytes())
        hashes[epoch] = digest.hexdigest()
    return hashes


def compare_states(before, after, fold, condition):
    assert set(before) == set(after)
    rows = []
    for key in before:
        x, y = before[key], after[key]
        assert x.dtype == y.dtype and x.shape == y.shape
        delta = y.double()-x.double()
        rows.append(dict(fold=fold, condition=condition, key=key, elements=x.numel(),
                         dtype=str(x.dtype), identical=bool(torch.equal(x,y)),
                         changed_elements=int(torch.count_nonzero(x!=y)),
                         max_absolute_difference=float(delta.abs().max()),
                         squared_difference_sum=float(delta.square().sum())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--runs-root", required=True, type=Path,
                        help="Directory containing the 48 fold{f}_{condition}_seed{s} run directories")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Audit completed runs while training continues; mark the result incomplete")
    args = parser.parse_args()
    repo, pixels_path, fits, output = [p.resolve() for p in (args.repo, args.pixels, args.runs_root, args.output)]
    cloud = repo / "experiments/video_kd_pilot/cloud_followup_20261206"
    sys.path.insert(0, str(cloud / "training_extension"))
    from fixed_student_kd import reference_module, predict, _tensor_hash, _state_hash
    reference = reference_module(repo)
    torch.set_num_threads(args.threads)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = repo / "experiments/video_kd_pilot/grouped_v2/manifest.csv"
    canonical_path = repo / "experiments/video_kd_pilot/train.py"
    extension_path = cloud / "training_extension/fixed_student_kd.py"
    manifest = pd.read_csv(manifest_path)
    dev = manifest.loc[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)].copy()
    assert len(dev) == 924 and dev.group.nunique() == 80 and dev["clip"].is_unique
    assert dev.groupby("group").fold.nunique().eq(1).all()
    cache = np.load(pixels_path, mmap_mode="r", allow_pickle=False)
    assert cache.shape == (2000,8,64,64,3) and cache.dtype == np.uint8
    required = ["done.json", "config.json", "membership.csv", "best.pt", "epoch_30.pt", "validation_predictions.csv.gz"]
    jobs, pending = [], []
    for seed in SEEDS:
        for fold in range(4):
            for condition in CONDITIONS:
                run = fits / f"fold{fold}_{condition}_seed{seed}"
                missing = [name for name in required if not (run/name).is_file()]
                if missing:
                    pending.append(dict(fold=fold, seed=seed, condition=condition, missing=";".join(missing)))
                else:
                    jobs.append((fold, seed, condition, run))
    pd.DataFrame(pending, columns=["fold","seed","condition","missing"]).to_csv(output/"pending_runs.csv", index=False)
    if pending and not args.allow_partial:
        raise ValueError(f"Only {len(jobs)}/48 complete runs. Use --allow-partial for a labelled intermediate audit.")
    if not jobs:
        raise ValueError("No complete runs are available")
    teacher_paths = {
        "C1": repo / "experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz",
        "scaled_C1": fits.parent / "targets/scaled_C1_training_logits.csv.gz",
        "C01": cloud / "head_targets/teacher_C0p1_training_logits.csv.gz",
    }
    teacher_tables = {key: pd.read_csv(path) for key, path in teacher_paths.items()}
    validations, expected_inputs, expected_membership, expected_streams = {}, {}, {}, {}
    for fold in range(4):
        rows = dev.loc[dev.fold.eq(fold)].copy()
        train_rows = dev.loc[dev.fold.ne(fold)].copy()
        frames = torch.from_numpy(cache[rows["index"].to_numpy(dtype=np.int64)])
        assert frames.reshape(len(frames), -1).any(dim=1).all()
        validations[fold] = (rows, frames, _tensor_hash(frames))
        train_frames = torch.from_numpy(cache[train_rows["index"].to_numpy(dtype=np.int64)])
        assert train_frames.reshape(len(train_frames), -1).any(dim=1).all()
        base_hashes = dict(train_x=_tensor_hash(train_frames), val_x=_tensor_hash(frames),
                           train_y=_tensor_hash(torch.tensor(train_rows.label.to_numpy(), dtype=torch.int64)),
                           val_y=_tensor_hash(torch.tensor(rows.label.to_numpy(), dtype=torch.int64)),
                           teacher_features=None)
        del train_frames
        expected_membership[fold] = pd.concat([
            train_rows.assign(role="train"), rows.assign(role="val")], ignore_index=True)[
                ["clip", "index", "label", "group", "fold", "role"]]
        for condition in CONDITIONS:
            target = None
            if condition != "CE":
                teacher = teacher_tables[condition]
                part = teacher.loc[teacher.fold.eq(fold)].set_index("clip", verify_integrity=True).loc[train_rows["clip"]]
                np.testing.assert_array_equal(part.clip_fold, train_rows.fold)
                np.testing.assert_array_equal(part.label, train_rows.label)
                assert part.clip_fold.ge(0).all() and part.clip_fold.ne(fold).all()
                margins = torch.tensor(part[["raw", "flip"]].to_numpy(), dtype=torch.float32)
                target = torch.stack([-margins / 2, margins / 2], dim=-1)
            expected_inputs[fold, condition] = dict(base_hashes, teacher_logits=_tensor_hash(target))
        for seed in SEEDS:
            expected_streams[fold, seed] = batch_stream_hashes(seed, len(train_rows), 60)
    records, details, artifacts = [], [], []
    prefix_records, prefix_states, prefix_details, prefix_curves, stream_records = [], [], [], [], []
    canonical_hash = sha(canonical_path)
    extension_hash = sha(extension_path)
    for fold, seed, condition, run in jobs:
        cfg, done = read_json(run/"config.json"), read_json(run/"done.json")
        assert cfg["provenance"]["fold"] == fold and cfg["seed"] == done["seed"] == seed
        assert cfg["config"]["epochs"] == done["epochs"] == done["selected_epoch"] == 30
        assert cfg["config"]["selection_epochs"] == [30] and cfg["config"]["refresh_bn"]
        assert cfg["config"]["feature_weight"] == done["projection_parameters"] == 0
        assert cfg["config"]["temperature"] == 2 and cfg["config"]["kd_until_epoch"] is None
        assert cfg["config"]["ce_weight"] == (1 if condition == "CE" else .5)
        assert cfg["config"]["logit_weight"] == (0 if condition == "CE" else .5)
        assert cfg["device"] == done["device"] == "cpu" and not done["bf16"]
        assert not cfg["provenance"]["held_out_pixels_read"]
        assert cfg["canonical_train_sha256"] == canonical_hash and cfg["extension_sha256"] == extension_hash
        rows, frames, frames_hash = validations[fold]
        assert cfg["inputs_sha256"] == expected_inputs[fold, condition]
        assert done["batch_stream_sha256"] == expected_streams[fold, seed][30]
        stream_records.append(dict(fold=fold, seed=seed, condition=condition, epochs=30,
            regenerated_sha256=expected_streams[fold, seed][30], matches_saved=True))
        membership = pd.read_csv(run/"membership.csv")
        assert len(membership) == 924 and membership["clip"].is_unique
        assert (membership.role.eq("val") == membership.fold.eq(fold)).all()
        assert (membership.fold>=0).all() and membership.groupby("group").role.nunique().eq(1).all()
        pd.testing.assert_frame_equal(membership, expected_membership[fold], check_dtype=False)
        assert sha(run/"membership.csv") == cfg["provenance"]["membership_sha256"]
        membership_val = membership.loc[membership.role.eq("val")].set_index("clip").loc[rows["clip"]]
        np.testing.assert_array_equal(membership_val["index"], rows["index"])
        np.testing.assert_array_equal(membership_val["label"], rows["label"])
        saved = pd.read_csv(run/"validation_predictions.csv.gz")
        assert set(saved.epoch) == {30} and len(saved) == len(rows)
        saved = saved.set_index("clip", verify_integrity=True).loc[rows["clip"]]
        np.testing.assert_array_equal(saved.label, rows.label)
        np.testing.assert_array_equal(saved.group, rows.group)
        assert saved.fold.eq(fold).all() and saved.seed.eq(seed).all()
        model = reference.Model(8).to(device="cpu", memory_format=torch.channels_last_3d)
        parameters = sum(p.numel() for p in model.parameters())
        assert parameters == done["parameters"] == 19258
        state = torch.load(run/"best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        assert not any("projection" in key for key in state)
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        before = _state_hash(model.state_dict())
        logits = predict(model, frames)
        assert before == _state_hash(model.state_dict())
        p = logits.double().softmax(1)[:,1].numpy()
        saved_p = saved.p.to_numpy()
        delta = p-saved_p
        changed = (p>.5)!=(saved_p>.5)
        check = dict(fold=fold, seed=seed, condition=condition, run=run.name, epoch=30,
                     validation_clips=len(rows), parameters=parameters, state_keys=len(state),
                     strict_canonical_load=True, projection_used=False, BN_refreshed_in_audit=False,
                     validation_hash_matches_training=True, all_input_hashes_match_training=True,
                     train_validation_membership_matches_frozen_manifest=True,
                     batch_flip_stream_regenerated=True, student_state_unchanged=True,
                     mean_absolute_probability_difference=float(np.abs(delta).mean()),
                     max_absolute_probability_difference=float(np.abs(delta).max()),
                     argmax_differences=int(changed.sum()),
                     equal_within_1e_6=bool(np.abs(delta).max()<=1e-6), best_sha256=sha(run/"best.pt"))
        records.append(check)
        details.append(rows[["clip","index","group","label"]].reset_index(drop=True).assign(
            fold=fold, seed=seed, condition=condition, saved_probability=saved_p,
            replay_probability=p, probability_difference=delta, argmax_difference=changed))
        artifacts.append(dict(fold=fold, seed=seed, condition=condition, best_sha256=sha(run/"best.pt"),
                              raw30_sha256=sha(run/"epoch_30.pt"), config_sha256=sha(run/"config.json"),
                              done_sha256=sha(run/"done.json"), predictions_sha256=sha(run/"validation_predictions.csv.gz")))
        if seed == SEEDS[0] and condition in {"CE","C1","C01"}:
            if condition == "CE":
                old = cloud / f"weight_grid/fold{fold}_lambda0_seed{seed}"
            elif condition == "C1":
                old = cloud / f"weight_grid/fold{fold}_lambda0.5_seed{seed}"
            else:
                old = cloud / f"intervention_grid/fold{fold}_C01_lambda05_seed{seed}"
            old_cfg, old_done = read_json(old/"config.json"), read_json(old/"done.json")
            assert old_done["batch_stream_sha256"] == expected_streams[fold, seed][old_done["epochs"]]
            old_curve = pd.read_csv(old/"curves.csv").set_index("epoch").loc[1:30]
            new_curve = pd.read_csv(run/"curves.csv").set_index("epoch").loc[1:30]
            curve_delta = new_curve.loss.to_numpy()-old_curve.loss.to_numpy()
            prefix_curves.append(pd.DataFrame(dict(fold=fold, seed=seed, condition=condition,
                epoch=np.arange(1,31), previous_loss=old_curve.loss.to_numpy(),
                current_loss=new_curve.loss.to_numpy(), loss_difference=curve_delta)))
            old_state = torch.load(old/"epoch_30.pt", map_location="cpu", weights_only=True)
            new_state = torch.load(run/"epoch_30.pt", map_location="cpu", weights_only=True)
            state_rows = compare_states(old_state, new_state, fold, condition)
            prefix_states.extend(state_rows)
            old_p = pd.read_csv(old/"validation_predictions.csv.gz")
            old_p = old_p.loc[old_p.epoch.eq(30)].set_index("clip", verify_integrity=True).loc[rows["clip"]]
            np.testing.assert_array_equal(old_p.label, rows.label)
            np.testing.assert_array_equal(old_p.group, rows.group)
            prior = old_p.p.to_numpy()
            probability_delta = p-prior
            old_predict, new_predict = prior>.5, p>.5
            y = rows.label.to_numpy()
            prefix_records.append(dict(
                fold=fold, seed=seed, condition=condition, old_run=str(old), new_run=str(run),
                compared_epoch=30, old_total_budget=old_done["epochs"], new_total_budget=done["epochs"],
                identical_initial_student=old_done["initial_state_sha256"]==done["initial_state_sha256"],
                identical_train_inputs=old_cfg["inputs_sha256"]["train_x"]==cfg["inputs_sha256"]["train_x"],
                identical_validation_inputs=old_cfg["inputs_sha256"]["val_x"]==cfg["inputs_sha256"]["val_x"],
                identical_teacher_tensor=old_cfg["inputs_sha256"]["teacher_logits"]==cfg["inputs_sha256"]["teacher_logits"],
                identical_train_labels=old_cfg["inputs_sha256"]["train_y"]==cfg["inputs_sha256"]["train_y"],
                identical_validation_labels=old_cfg["inputs_sha256"]["val_y"]==cfg["inputs_sha256"]["val_y"],
                identical_trainer_source=old_cfg["extension_sha256"]==cfg["extension_sha256"],
                previous_full_batch_stream_regenerated=True, current_full_batch_stream_regenerated=True,
                identical_first_30_batch_flip_stream=True,
                first_epoch_loss_difference=float(curve_delta[0]),
                first_different_loss_epoch=int(np.flatnonzero(curve_delta)[0]+1) if np.any(curve_delta) else None,
                old_torch=old_cfg["torch_version"], new_torch=cfg["torch_version"],
                old_threads=old_cfg["threads"], new_threads=cfg["threads"],
                identical_raw_state=all(r["identical"] for r in state_rows),
                raw_state_changed_elements=sum(r["changed_elements"] for r in state_rows),
                raw_state_max_absolute_difference=max(r["max_absolute_difference"] for r in state_rows),
                validation_clips=len(rows),
                mean_absolute_probability_difference=float(np.abs(probability_delta).mean()),
                max_absolute_probability_difference=float(np.abs(probability_delta).max()),
                argmax_differences=int(np.count_nonzero(old_predict!=new_predict)),
                previous_macro_f1=f1(y,old_predict), current_macro_f1=f1(y,new_predict)))
            prefix_details.append(rows[["clip","index","group","label"]].reset_index(drop=True).assign(
                fold=fold, seed=seed, condition=condition, previous_probability=prior,
                current_probability=p, probability_difference=probability_delta,
                argmax_difference=old_predict!=new_predict))
        pd.DataFrame(records).to_csv(output/"checkpoint_verification.csv", index=False)
        print(json.dumps({k:check[k] for k in ["fold","seed","condition","max_absolute_probability_difference","argmax_differences"]}), flush=True)
        del model
    checks = pd.DataFrame(records)
    pd.concat(details,ignore_index=True).to_csv(output/"per_clip_verification.csv.gz",index=False)
    pd.DataFrame(artifacts).to_csv(output/"source_artifact_hashes.csv",index=False)
    pd.DataFrame(stream_records).to_csv(output/"batch_stream_verification.csv",index=False)
    pd.DataFrame(prefix_records).to_csv(output/"previous_prefix_summary.csv",index=False)
    pd.DataFrame(prefix_states).to_csv(output/"previous_prefix_state_differences.csv",index=False)
    if prefix_details:
        pd.concat(prefix_details,ignore_index=True).to_csv(output/"previous_prefix_predictions.csv.gz",index=False)
        pd.concat(prefix_curves,ignore_index=True).to_csv(output/"previous_prefix_training_curves.csv",index=False)
    provenance = dict(
        expected_models=48, models_checked=len(records), complete=len(records)==48,
        clip_model_comparisons=int(checks.validation_clips.sum()), parameters=19258,
        all_strict_canonical_loads=bool(checks.strict_canonical_load.all()), projection_used=False,
        BN_recalibration_performed=False, inputs_match_training=bool(checks.all_input_hashes_match_training.all()),
        membership_matches_frozen_manifest=bool(checks.train_validation_membership_matches_frozen_manifest.all()),
        batch_flip_streams_regenerated=bool(checks.batch_flip_stream_regenerated.all()),
        max_absolute_probability_difference=float(checks.max_absolute_probability_difference.max()),
        argmax_differences=int(checks.argmax_differences.sum()),
        all_equal_within_1e_6=bool(checks.equal_within_1e_6.all()),
        old_prefix_comparisons=len(prefix_records), expected_old_prefix_comparisons=12,
        old_prefix_interpretation="Observe actual raw state and prediction differences; identical prefix is not assumed or enforced",
        scope="Each model's raw validation clips from the frozen 924-clip development set; no heldout or external inference",
        execution=dict(torch=str(torch.__version__),device="cpu",precision="float32 forward, float64 final softmax",threads=args.threads),
        unchanged_checkpoints_predictions_and_model_source=True,
        pixels_sha256=sha(pixels_path),manifest_sha256=sha(manifest_path),canonical_model_sha256=canonical_hash,
        unchanged_training_extension_sha256=extension_hash,
        teacher_source_sha256={key:sha(path) for key,path in teacher_paths.items()},
        script_sha256=sha(Path(__file__)),
        tolerance_note="1e-6 probability tolerance is an engineering check, not statistical equivalence")
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    prefix = pd.DataFrame(prefix_records)
    prefix_text = "本批尚无历史前缀对照。"
    if len(prefix):
        prefix_text = (
            f"本批已比较 {len(prefix)}/12 个 seed=20261121 的 CE/C1/C01 模型。"
            f"原始第30轮状态逐元素相同的有 {int(prefix.identical_raw_state.sum())} 个；"
            f"历史与本轮第30轮验证判决共改变 {int(prefix.argmax_differences.sum())} 个片-模型组合。"
            "这是历史再训练对照，不能替代本轮模型内部四条件配对。\n\n"
            "`previous_prefix_training_curves.csv` 逐轮记录历史与本轮训练损失；"
            "若第1轮已经不同，就发生在历史第5轮首次评价之前。"
            "不能将这种差异归因于省略第5/10/15/20轮评价。"
            "完整的历史60轮和本轮30轮 batch/flip 流均由相同种子重新生成并核对归档 hash，"
            "前30轮采样前缀相同。旧环境未保存CPU型号与全部后端设置，不能从版本号相同推断数值路径相同。"
            "单个同环境评价频率探针另存于 `../prefix_cadence_probe/`，不进入主要48模型分析。"
        )
    readme = f"""# 固定第30轮 checkpoint 审计

## 当前结果

本次审计完成 **{len(records)}/48** 个模型，`complete={str(len(records)==48).lower()}`。
直接加载交付的 `best.pt`，用未改动的 canonical `Model(8)` 回放
**{int(checks.validation_clips.sum()):,}** 个片-模型组合，分类判决差异为
**{int(checks.argmax_differences.sum())}**，最大概率绝对差为
**{float(checks.max_absolute_probability_difference.max()):.17g}**。

全部已审计模型均严格加载为 **19,258** 个参数；没有 projection、forward hook 或额外预测分支。
审计只对冻结开发集中的原始验证视图推理，不刷新 BN，不读入留出集或外部视频。
`best.pt` 已包含训练时仅使用训练片重估的 BN 状态；`epoch_30.pt` 保存的是重估前的原始训练状态。
两种状态用途不同，审计没有将它们互换。

## 数据与协议核对

- 对每个外层折，重新从冻结 manifest 提取训练/验证片并核对完整 `membership.csv` 与素材组隔离。
- 从缓存重新计算 train_x、train_y、val_x、val_y hash，并按原加载规则重新构造训练教师张量；逐项核对配置中的全部输入 hash。
- C1 与 C=.1 使用仓库已归档分数；scaled_C1 使用相邻 `targets/` 中已归档的训练分数，不重新拟合教师。
- 核对原始 canonical 模型与训练器源码 hash、T=2、CE/KD 权重、feature=0、CPU float32、总轮数30且唯一评价轮为30。
- 重新生成每个种子与外层折的 batch/flip 流并核对其 hash。
- 推理前后 state hash 相同，确认审计不修改交付模型。

## 与历史第30轮的对照

{prefix_text}

## 产物

- `checkpoint_verification.csv`：每模型的加载、输入与预测回放检查。
- `per_clip_verification.csv.gz`：每条验证片的保存概率、回放概率和判决差异。
- `source_artifact_hashes.csv`、`batch_stream_verification.csv`：模型及采样流证据。
- `previous_prefix_summary.csv`、`previous_prefix_state_differences.csv`、`previous_prefix_predictions.csv.gz`、`previous_prefix_training_curves.csv`：历史前缀的实际差异。
- `provenance.json`、`pending_runs.csv`：范围、执行环境、源码与输入 hash、未完成模型。

## 复算

```bash
python <experiment>/audit_checkpoints.py \\
  --repo <repository> \\
  --pixels <development_cache.npy> \\
  --runs-root <experiment>/fits \\
  --output <experiment>/audit \\
  --threads 2
```

实验目录应保留同层 `fits/` 与 `targets/`。默认要求48个模型全部齐全；
训练中检查可加 `--allow-partial`，产物会明确标记未完成。
概率误差阈值1e-6是工程回放检查，不是统计等价性界值。
"""
    (output/"README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(provenance,indent=2),flush=True)
    if not checks.equal_within_1e_6.all() or checks.argmax_differences.sum():
        raise SystemExit("A delivered checkpoint does not reproduce its saved epoch-30 decisions/probabilities; inspect audit output")


if __name__ == "__main__":
    main()
