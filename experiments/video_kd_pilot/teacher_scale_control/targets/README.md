# 教师分数尺度控制：仅训练片计算的四折目标

本目录已实际生成一套 `scaled_C1` 训练目标。它把每折原 C=1 教师的原图与翻转 margin 乘以同一个正数，使该折训练视图的平均绝对 margin 与归档 C=0.1 教师一致。C=0.1头没有重新拟合，直接读取已保存的目标。

## 定义与核验

margin为两类logit之差 `m=z1-z0`。每折的系数为：

\[
a_f=\frac{\operatorname{mean}_{i\in train_f,v\in\{raw,flip\}}|m^{C01}_{iv}|}
{\operatorname{mean}_{i\in train_f,v\in\{raw,flip\}}|m^{C1}_{iv}|},
\qquad m^{scaled}_{iv}=a_f m^{C1}_{iv}.
\]

代码严格复用main独立复核的计算顺序：每片先对raw/flip绝对值取平均，再在该折训练片间平均。两视图数量相同，等价于对全部训练视图平均。系数计算本身不使用标签；训练标签仅用于成员核验及描述性分层。

| outer fold | 训练片 | 训练视图 | 正比例系数 | scaled与C=.1的平均绝对margin |
|---|---:|---:|---:|---:|
| 0 | 704 | 1,408 | 0.6116492842187219 | 5.079916 |
| 1 | 705 | 1,410 | 0.6292399579666293 | 5.159724 |
| 2 | 698 | 1,396 | 0.6194075697369715 | 5.123606 |
| 3 | 665 | 1,330 | 0.6252642341550156 | 4.910215 |

四个系数与main `independent_review/score_scale_by_fold.csv`中的已存值完全相同。每折平均绝对目标幅度在浮点容差内相同。共2,772个训练“折—短片”实例、5,544个视图，涉及同一924条开发片与80个素材组；重复训练成员与两视图不代表独立视频。

所有输出均由该outer fold的训练片构成。原C1输入中另外1,760行只参与身份筛选，不进入系数或目标统计；C=.1输入本身只有对应训练行。没有使用该折验证片或锁定留出片计算比例、拟合头或调整目标。

## 保留了什么，仍然不同的是什么

- 同一折内的float64教师margin严格排序和符号保持。原图、翻转共用系数，没有按类别、视图或短片分别调幅。
- 实际训练会转成float32；已检查严格有序对没有逆序、符号无变化。fold1有一对原本在float32舍入后相等的分数被拆开，属于舍入平局变化；不能把全部float32秩数组描述为逐位相同。明细见`rank_and_sign_checks.csv`。
- 原C1和scaled教师对5,544个训练视图的分类均正确；真实C=.1分别在四折产生7、3、3、5个训练视图错误，共18个符号差异。
- scaled与真实C=.1每个视图的T2概率仍有差异，平均绝对差在四折为0.01546、0.01388、0.01387、0.01530。平均熵很接近，但没有强制相等。

因此，真实C=.1与scaled_C1学生的差异检验的是**统一平均幅度匹配后，剩余教师目标变化的合并效果**。残余包括每片间距、类条件偏移、少量顺序变化以及符号变化；不能单独命名为“排名效应”。本控制匹配一个平均绝对margin，不匹配完整分布、方差、每类均值、熵或真实学生梯度。

这也是训练干预，不能与乘一个已训练学生输出的后处理混为同一操作。正比例后处理保留单模型默认判决和折内AUC；软化教师后重新训练，学生的边界与排序可以发生变化。由于各折比例不同，不应合并不同折分数后以pooled AUC声称排序不变。

## 复现与训练入口

构建目标：

```bash
python build_scaled_targets.py --repo /path/to/graduate-paper --output /path/to/scale_followup/targets
```

学生直接使用原训练扩展，不需替换loader或损失：

```text
--lambda-kd .5 --temperature 2
--teacher-logits /path/to/scale_followup/targets/scaled_C1_training_logits.csv.gz
--epochs 30 --selection-epochs 30
```

`run_grid.py`准备了CE、C1、scaled_C1、C01四组，四个素材折与种子20261121/22/23，共48个30轮运行；只评价第30轮，不做选轮。运行由主线程启动，本目录的目标构建不训练任何学生。

## 文件

- `scaled_C1_training_logits.csv.gz`：训练目标，列为fold/clip/clip_fold/label/group/raw/flip。
- `scales.csv`：比例、来源均幅、残余目标差异及训练视图错误数。
- `training_membership.csv`：每折训练成员及原像素索引。
- `training_target_pairs.csv.gz`：5,544个训练视图的C1/scaled/C01 margin、T2概率、熵及残差。
- `rank_and_sign_checks.csv`：逐折、两视图及各类别的排序/符号与舍入检查。
- `provenance.json`：公式、数据范围、来源与目标文件哈希，以及未重新拟合教师的声明。

比例来源：[main@3e3cbc2的独立复核代码](https://github.com/Sparkling-Flames/graduate-paper/blob/3e3cbc2e23467f482a7cc2d5549e877fb869d695/experiments/video_kd_pilot/cloud_followup_20261206/independent_review/review.py)。
