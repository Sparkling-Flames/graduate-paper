# 用 MotionSense 补充 UCI HAR 的蒸馏训练

这是两套手机数据的五分类对照。每组各训练一个宽教师和九个轻量学生，学生按相同种子和训练方法配对。结果应在两组五分类模型之间比较。原论文的[六分类 UCI 实验](../uci_kd_thesis/正式测试结果.md)另外保留。[运行前协议](protocol.md)

## 实测结果

**MotionSense 的训练数据显著扩大了这组模型适用的手机佩戴场景。在 UCI 上，混合训练对蒸馏学生没有带来提升。** 两组各用 17 名 UCI 训练者的 4,776 个候选窗，联合组额外使用 16 名 MotionSense 训练者的 12,851 个候选窗。每次更新中，两组有半批完全相同的 UCI 窗，另一半按相同类别分别抽取 UCI 或 MotionSense 窗。两组各训练十个模型，在相同 UCI 验证人员上选轮。

下表为留出人员的五类 macro-F1（%）。学生先合并一套数据中的测试窗口计算分数，再平均三个配对种子。UCI 为九人、2,410 窗；MotionSense 为四人、3,289 窗。

| 模型 | UCI 测试 · 仅 UCI 训练 | UCI 测试 · 联合训练 | MotionSense 测试 · 仅 UCI 训练 | MotionSense 测试 · 联合训练 |
| --- | ---: | ---: | ---: | ---: |
| 教师（CE） | 92.19 | 90.38 | 4.94 | 91.61 |
| 硬标签学生 | 87.36 | 89.56 | 13.34 | 84.77 |
| 标签平滑学生 | 90.07 | 89.03 | 5.73 | 85.52 |
| 蒸馏学生 | 89.80 | 88.92 | 11.72 | 87.78 |

- **补数据能否缓解 UCI 过拟合？** 蒸馏学生的 UCI 测试成绩三个种子分别变化 −0.64、−0.78、−1.24 个百分点。UCI 训练与测试的 macro-F1 差距，仅 UCI 组为 6.12 个百分点，联合组为 6.07 个百分点。此配方下，缩小的差距仅约 0.05 个百分点，测试成绩反而略降。硬标签学生则提高 2.20 个百分点，数据来源的效果随训练方式而变。
- **补数据能否覆盖另一种佩戴场景？** 蒸馏学生在 MotionSense 测试人员上提高 76.06 个百分点。在训练集的站立窗内，分别求每窗重力三轴均值，再逐轴取中位数，UCI 为 (1.010, −0.166, −0.009) g，MotionSense 为 (−0.040, 0.984, −0.004) g。两库的重力模长中位数接近 1 g，但主要分量落在不同设备轴。本次保留原设备轴向；腰部模型直接应用到口袋数据时的低分，需要放在这一条件下理解。此比较没有单独分离轴向、佩戴部位、设备和人员的贡献。
- **蒸馏是否比简单平滑更有用？** 在同一联合训练条件下，KD−LS 在 UCI 为 −0.12 个百分点；在 MotionSense 测试为 +2.26 个百分点，三个种子分别为 +3.31、−0.59、+4.06。MotionSense 四名开发验证人员上，联合 KD 为 77.56%，LS 为 78.85%，排序与测试相反。跨场景训练的价值明确，蒸馏的额外收益仍随人群和种子而变。

UCI 测试人员在先前六分类论文中已经评过。MotionSense 四人的本轮成绩来自模型冻结后的评价。本次 UCI 与 MotionSense 都保留共有五类，六分类原表另列。PAMAP2 的腕、胸、踝数据已用于[多部位对照](../exploration_20261127/sensors/README.md)，与本轮手机联合实验分开。

## 怎样复现

从仓库根目录使用[项目 Python 环境](../../docs/HAR环境.md)运行，准备好 [UCI HAR 和 MotionSense](../../data/README.md)。本实验在 CPU 上执行。使用[共同五类的读取函数](../exploration_20261127/pooling/run_pooling.py)从 MotionSense 按试次切窗。UCI 读取官方 ZIP。

```powershell
$experiment = 'experiments/uci_motion_kd'
$output = "$experiment/reproduction"
python "$experiment/run_joint.py" train --out $output
python "$experiment/run_joint.py" evaluate --out $output
```

每组训练时只用 UCI 四人验证集选轮。所有模型训练完毕后，从[冻结清单](results/freeze.json)载入权重，分别在两库上评分。[逐窗预测](results/predictions.npz)可独立复算[逐种子差值](results/paired.csv)和[逐人、逐类成绩](results/scores.csv)。其中 `uci` 表示仅 UCI 训练，`joint` 表示 UCI 和 MotionSense 各供每一批的半数窗口。差值的单位为 macro-F1 百分点。[各条件汇总](results/means.csv)
