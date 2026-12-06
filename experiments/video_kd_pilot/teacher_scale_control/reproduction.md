# 复现本轮尺度对照

所有命令从仓库根目录运行；使用 Python 3.12、PyTorch 2.7.1+cpu、NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、scikit-learn 1.8.0、PyAV 16.1.0。完整环境与像素复用核验见 `data/`。

本轮复用仓库原训练器，不修改网络、损失、优化器或加载器。当前目录记作 `experiments/video_kd_pilot/teacher_scale_control`。输出使用全新目录，避免覆盖已归档检查点。

## 1. 重建开发像素

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/rebuild_development_pixels.py \
  --repo . --output /tmp/undergrad112_scale_pixels --workers 5
```

只解码开发集 924 条片，其他缓存行保持零；脚本从原始公开 RLVS 档案读取所需字节。核对生成的 `decoded_development.csv` 中每片 `pixel_sha256` 与本目录 `data/decoded_development.csv`。归档不包含视频或 2000 行像素缓存。原重建脚本的历史 `pixel_scope.json` 文案说“old pixel-cache hashes unavailable”，本轮新增 `input_reuse_audit.json` 明确给出与上一轮 924 个像素 hash 全部吻合的结果。

## 2. 只用训练片构建教师目标

```bash
python experiments/video_kd_pilot/teacher_scale_control/build_scaled_targets.py \
  --repo . --output /tmp/undergrad112_scale_targets
```

四折比例必须等于已归档 `targets/scales.csv`。不重新拟合 C=.1 头，不用验证片拟合比例。

## 3. 训练全部配对学生

```bash
python experiments/video_kd_pilot/teacher_scale_control/run_grid.py \
  --repo . --pixels /tmp/undergrad112_scale_pixels/rlvs_development_rgb.npy \
  --targets-dir /tmp/undergrad112_scale_targets \
  --output /tmp/undergrad112_scale_fits --jobs 2 --threads 4 \
  --seed-list 20261121 20261122 20261123
```

运行 CE、C1、scaled_C1、C01 四组 × 四折 × 三种子，共 48 个学生；每个模型只训练至第 30 轮，仅评价第 30 轮。使用原训练器的 `best.pt` 文件名，但此处只有一个可评价终点，并不做验证选轮。

`best.pt` 是仅用训练片重估 BN 后的直接推理权重；`epoch_30.pt` 是未重估 BN 的原训练末态；`last.pt` 与 `epoch_30.pt` 的各张量相同。不要把原始 epoch 检查点不经相应 BN 处理直接与保存验证预测相比。

## 4. 聚合和逐权重回放

```bash
python experiments/video_kd_pilot/teacher_scale_control/analysis/aggregate.py \
  --repo . --runs-root /tmp/undergrad112_scale_fits \
  --scales /tmp/undergrad112_scale_targets/scales.csv \
  --output /tmp/undergrad112_scale_analysis --stage report
python experiments/video_kd_pilot/teacher_scale_control/audit_checkpoints.py \
  --repo . --pixels /tmp/undergrad112_scale_pixels/rlvs_development_rgb.npy \
  --runs-root /tmp/undergrad112_scale_fits --output /tmp/undergrad112_scale_audit
```

默认聚合器只做 inventory。`--stage report` 需全部 48 个运行完整、配置与配对核对通过才生成总结果。审计器直接加载 `best.pt` 到原 Model(8)，不重新估计 BN。

## 解释范围

三种子均使用同一批 924 条开发片、80 素材组。这里的 2772 是每个条件的判断次数，不是 2772 条不同短片。AUC、NLL 与 macro-F1 先分别计算各折，再平均四折与三种子。组 bootstrap 固定已训练网络和已估计尺度，不含重训、另取种子或另取数据集的不确定性。

同版本 PyTorch、相同输入、初始化和 batch/flip 流不保证跨运行环境逐位重现训练轨迹。本轮所有条件同环境重训，历史单种子只作再现审计，未混入效果比较；具体边界见主报告与 `audit/`。
