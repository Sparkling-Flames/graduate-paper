# 分步复现

从完整仓库根目录运行。原学生还依赖仓库`studies/har_cnn_20261126/...`下的公共代码，仅复制本目录不足以训练。所有新输出使用独立目录；交付目录是证据归档，不是可续训缓存。

## 环境

实际运行Python3.12.16、PyTorch2.7.1+cpu、NumPy2.3.5、pandas2.2.3、SciPy1.17.0、scikit-learn1.8.0、PyAV16.1.0、threadpoolctl3.6.0。绘图使用Matplotlib3.10.8。云端无GPU，学生float32；旧GPU归档可能为bfloat16，勿混为同一次配对。

有可用科学计算环境时直接运行；若新建CPU环境，可按下列版本安装：

```bash
python -m venv /tmp/kd_env
/tmp/kd_env/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
/tmp/kd_env/bin/python -m pip install -r experiments/video_kd_pilot/cloud_followup_20261206/requirements-analysis.txt
```

以下`python`表示装有上述依赖的解释器。

## 只复算统计，不下载视频

```bash
KD_REPO="$(pwd)"
KD_FOLLOWUP="${KD_REPO}/experiments/video_kd_pilot/cloud_followup_20261206"
KD_RUN="/tmp/undergrad112_cloud_reproduction"

python "${KD_FOLLOWUP}/fit_analysis/aggregate.py" \
  --repo "${KD_REPO}" --cloud-root "${KD_FOLLOWUP}" \
  --output "${KD_RUN}/fit_analysis" --stage all

python "${KD_FOLLOWUP}/prediction_mechanism/analyze.py" \
  --repo "${KD_REPO}" --output "${KD_RUN}/prediction_mechanism"
```

第一个命令验证24个已存学生、七档逐片预测、初始化/随机流/数据哈希及分组，重新计算指标和条件组重抽区间。第二个复算旧GPU开发预测的后处理机制诊断。二者不需要解码视频。

## 重建真实开发片缓存

```bash
python "${KD_FOLLOWUP}/rebuild_development_pixels.py" \
  --repo "${KD_REPO}" --output "${KD_RUN}/data" --workers 5
```

来源是原始公开Kaggle RLVS档案：
`https://www.kaggle.com/api/v1/datasets/download/mohamedmustafa/real-life-violence-situations-dataset`。

脚本导入仓库`fetch_rlvs.read_range`与`prepare.decode`，按ZIP范围读取924条开发片，核验成员CRC、尺寸、取帧位置及原清单元数据。未选行保持0；约196.6MB的uint8缓存仍使用原2000行索引。此次下载约0.891GB范围内容，具体网络开销随上游服务而变。上游需要支持HTTP Range；服务失效时不要用随机数据替代。GitHub分析Release不含该RGB缓存。

Git归档只保留逐片解码回执和哈希，不包含视频、像素缓存或临时签名下载地址。相同源文件/版本/取帧不保证跨解码后端逐字节一致。

## 重训第一阶段16模型

```bash
python "${KD_FOLLOWUP}/run_weight_grid.py" \
  --repo "${KD_REPO}" --pixels "${KD_RUN}/data/rlvs_development_rgb.npy" \
  --output "${KD_RUN}/weight_grid" --seed 20261121 --jobs 2 --threads 4
```

四折×λ={0,.1,.25,.5}，T2，60轮，原学生、B32、AdamW lr=.001/wd=.0001。不根据中途结果改变预算。`--jobs`与`--threads`只控制资源；不同线程/算术后端可能导致微小数值差异。精确比较须保存自己的配对CE和λ=.5锚点。

## 准备两项干预并重训8模型

```bash
python "${KD_FOLLOWUP}/head_targets/build_c01_targets.py" \
  --repo "${KD_REPO}" --output "${KD_RUN}/head_targets" --threads 2

python "${KD_FOLLOWUP}/feature_target_geometry/export_centered_targets.py" \
  --repo "${KD_REPO}" --geometry "${KD_FOLLOWUP}/feature_target_geometry" \
  --output "${KD_RUN}/centered_targets"

python "${KD_FOLLOWUP}/run_interventions.py" \
  --repo "${KD_REPO}" --pixels "${KD_RUN}/data/rlvs_development_rgb.npy" \
  --c01-logits "${KD_RUN}/head_targets/teacher_C0p1_training_logits.csv.gz" \
  --centered-targets "${KD_RUN}/centered_targets" \
  --output "${KD_RUN}/intervention_grid" --seed 20261121 --jobs 2 --threads 4
```

centered cache由已有冻结教师features.npz确定性导出。每折只含训练片，教师均值及成员/哈希保存在归档中；四份重复中心化向量可由上述脚本重建，不额外存进Git。

## 梯度与交付权重复核

```bash
python "${KD_FOLLOWUP}/gradient_probe.py" \
  --repo "${KD_REPO}" --pixels "${KD_RUN}/data/rlvs_development_rgb.npy" \
  --output "${KD_RUN}/gradient_mechanism" --threads 4
```

此命令重放原归档检查点，不训练新学生。重建输入与原GPU预测的一致性审计、以及新best.pt交付验真入口，分别见[input_replay_audit/README.md](input_replay_audit/README.md)和[checkpoint_delivery_audit/README.md](checkpoint_delivery_audit/README.md)。它们需要真实像素。

`best.pt`已按训练片重估BN，可直接严格载入原学生。`epoch_30.pt`保存训练时原始BN状态；其对应的七档记录是BN重估后的评价，直接载入raw权重推理不能保证相同预测。feature投影不应加载到部署模型。

## 给本地输入匹配实验的目标分布检查

```bash
python "${KD_FOLLOWUP}/compare_teacher_targets.py" \
  --repo "${KD_REPO}" \
  --left-logits "${KD_REPO}/experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz" \
  --right-logits /absolute/path/to/matched_teacher_logits.csv.gz \
  --output "${KD_RUN}/matched_target_comparison" --temperature 2
```

输入CSV使用原teacher_logits的`fold,clip,clip_fold,label,raw,flip`格式。工具严格筛选每折训练片，仅描述训练margin、温度后概率与熵、两视图一致性；不会调温度、调权重或使用验证片挑目标。
