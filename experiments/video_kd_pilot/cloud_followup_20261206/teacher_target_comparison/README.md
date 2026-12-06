# 两套教师训练目标的配对比较

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

本次左侧为仓库原 C=1 教师头，右侧为本轮 C=0.1 教师头，温度均为 T=2。两者使用原冻结 R3D-18 特征；这次结果不是输入匹配实验。

## 本次实测

严格按固定 manifest 筛选各外层折的训练片，共 2,772 个“折—短片”实例、5,544 个 raw/flip 视图实例；总体涉及 924 条开发片。原 C=1 输入中另有 1,760 行不属于相应折的训练集合，按身份过滤，不参与标签、margin、概率或指标计算。

| 总体指标 | 原 C=1 | C=0.1 |
|---|---:|---:|
| 训练视图准确率 | 100.0000% | 99.6753% |
| 平均绝对 margin | 8.1616 | 5.0705 |
| 平均目标熵，T=2，nats | 0.1565 | 0.3028 |
| 平均最大类概率，T=2 | 0.95255 | 0.88876 |
| q 与真实类别的 Pearson 相关 | 0.99046 | 0.96621 |
| raw/flip 预测类别一致率 | 100.0000% | 99.4949% |
| raw/flip 的平均绝对 q 差 | 0.02300 | 0.03039 |

两套目标的平均绝对 margin 差为 **3.0925**，平均绝对 q 差为 **0.06396**；整体 q Pearson 相关为 **0.99155**，非暴力/暴力类内分别为 **0.97527 / 0.97086**。高相关与明显的目标尺度变化可以同时出现。

## 定义与解释边界

- margin 为 `z1−z0`；教师两类 logits 对应 `[-margin/2,+margin/2]`；`q = sigmoid(margin/T)` 是暴力类概率。准确率使用 `margin>0`，零 margin 判为类别 0。
- 熵使用自然对数。总体按训练视图实例汇总；同一短片重复出现在三个折的训练集合，raw/flip 也相关，因此这些实例不是 5,544 个独立视频。
- 既报告 `corr(q,label)` 与类条件 q 均值，也报告两套 q 在每个真实类别内的相关，以区分标签分离和类内目标变化。常量序列的相关系数输出为空值。
- 这是训练目标的描述性检查，没有学生训练、学生梯度、验证性能或泛化结论。CSV 必须扫描 fold/clip 身份；脚本在访问不属于训练集合的标签及 margin 前将其排除。
- 对 `T² KL`，学生单个 logit 的 KD 梯度含有 `T(p_s^T−q_t^T)`。因此即使 T、λ 相同，教师目标改变仍可能改变监督尺度；目标统计本身也不能给出真实学生参数梯度的大小。
- 本地输入匹配若同时改变教师置信度、类内排序或误差，学生涨分不能全部归因于内容匹配。应同时报告目标变化，结合配对实验作有限解释。

## 调用与文件

从当前工作区复算本例：

```bash
python cloud_audit/compare_teacher_targets.py --repo graduate-paper --left-logits graduate-paper/experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz --right-logits cloud_audit/head_targets/teacher_C0p1_training_logits.csv.gz --output cloud_audit/teacher_target_comparison --temperature 2
```

本地比较输入匹配两臂时，只需将 `--left-logits`、`--right-logits` 换为对应教师目标缓存，并使用新输出目录。两份 CSV 均需提供 `fold/clip/clip_fold/label/raw/flip`；`group` 可选，若存在则须与 manifest 一致。

- `teacher_summary.csv`：每折与总体的两套教师统计。
- `paired_summary.csv`：每折与总体的配对目标差异及类内相关。
- `paired_training_targets.csv.gz`：5,544 行训练视图配对值。
- `training_membership.csv`：2,772 行训练实例身份。
- `scope.json`：定义、范围、排除行数及选定目标/脚本 hash。
