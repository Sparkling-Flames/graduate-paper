# 固定第30轮 checkpoint 审计

## 当前结果

本次审计完成 **48/48** 个模型，`complete=true`。
直接加载交付的 `best.pt`，用未改动的 canonical `Model(8)` 回放
**11,088** 个片-模型组合，分类判决差异为
**0**，最大概率绝对差为
**1.1102230246251565e-16**。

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

本批已比较 12/12 个 seed=20261121 的 CE/C1/C01 模型。原始第30轮状态逐元素相同的有 0 个；历史与本轮第30轮验证判决共改变 198 个片-模型组合。这是历史再训练对照，不能替代本轮模型内部四条件配对。

`previous_prefix_training_curves.csv` 逐轮记录历史与本轮训练损失；若第1轮已经不同，就发生在历史第5轮首次评价之前。不能将这种差异归因于省略第5/10/15/20轮评价。完整的历史60轮和本轮30轮 batch/flip 流均由相同种子重新生成并核对归档 hash，前30轮采样前缀相同。旧环境未保存CPU型号与全部后端设置，不能从版本号相同推断数值路径相同。单个同环境评价频率探针另存于 `../prefix_cadence_probe/`，不进入主要48模型分析。

## 产物

- `checkpoint_verification.csv`：每模型的加载、输入与预测回放检查。
- `per_clip_verification.csv.gz`：每条验证片的保存概率、回放概率和判决差异。
- `source_artifact_hashes.csv`、`batch_stream_verification.csv`：模型及采样流证据。
- `previous_prefix_summary.csv`、`previous_prefix_state_differences.csv`、`previous_prefix_predictions.csv.gz`、`previous_prefix_training_curves.csv`：历史前缀的实际差异。
- `provenance.json`、`pending_runs.csv`：范围、执行环境、源码与输入 hash、未完成模型。

## 复算

```bash
python <experiment>/audit_checkpoints.py \
  --repo <repository> \
  --pixels <development_cache.npy> \
  --runs-root <experiment>/fits \
  --output <experiment>/audit \
  --threads 2
```

实验目录应保留同层 `fits/` 与 `targets/`。默认要求48个模型全部齐全；
训练中检查可加 `--allow-partial`，产物会明确标记未完成。
概率误差阈值1e-6是工程回放检查，不是统计等价性界值。
