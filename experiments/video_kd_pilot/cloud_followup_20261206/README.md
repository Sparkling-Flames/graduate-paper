# 本科112：固定19,258参数学生的云端互补实验

2026-12-06。实验基于 `main@cc9b54ee9abff07f640628f1442f5d1c15db184d`。本地线程负责师生输入匹配；本目录记录互补的云端工作。保持原本科论文学生、数据分组与评价口径。

合并后，本机回放了全部学生的选中权重与第 30 轮权重，并补做了按 CE 置信度分层的纠错分析及只缩放输出分数的对照。[独立复核与论文取舍](independent_review/README.md)

## 核心结论

**已实际完成24个60轮学生训练：四折 × 一个配对种子 × 六种设置。降低输出蒸馏权重、加强教师头正则化、增加一组中心化特征监督，都没有给出稳定超过原C1/T2/λ=.5设置的F1证据。** C=.1教师头对学生NLL有明确的条件性改善信号，值得保留；当前证据不支持把它直接写成分类性能已经解决。

- **降低λ没有胜过原λ=.5。** 固定30轮的F1为CE 76.57、λ=.1 77.89、λ=.25 77.57、λ=.5 78.64；各自选轮为78.94、79.33、80.32、80.38。仅凭梯度范数偏大不能认定应该降低KD权重。
- **C=.1改善学生概率质量，F1改善不稳定。** 与C1/λ=.5相比，selected NLL从.54173降至.44182；F1只增加.23点，而fixed30 F1下降1.70点。
- **本次CE+中心化feature没有稳定净收益。** fixed30比CE低.60点，selected高.85点；两种口径都未超过原logit KD。它是一个特定的简化配置，不代表所有feature KD均无效。
- **没有观察到原T2下普遍的CE/KD参数梯度反向。** 224个固定训练批次—检查点组合的余弦均为正；温度与目标尺度会改变梯度大小，但这不等于已识别唯一故障。
- **本地输入匹配仍有优先价值。** 完成当前两臂后，再判断是否需要一个“同帧、同视野、教师保留较高分辨率”的中间对照；不要同时扩展多个维度的搜索。

以上是**开发集、单种子的探索结果**。四折不是四个独立训练种子；未执行新的209片留出或外库测试。所有新方法均与本轮CPU float32重训的CE和λ=.5比较，不能把CPU与旧GPU之间的差异称为方法增益。

## 1. 真实训练结果

每种设置的四折都训练60轮，预先保存5、10、15、20、30、45、60轮预测。`fixed30`统一比较第30轮；`selected`各自按开发验证macro-F1、较低NLL、较早轮次依次选轮。均先仅用该折训练原图及翻转逐层重估BN。下表为四折等权均值，F1为百分数。

| 设置 | fixed30 F1 | fixed30 AUC | fixed30 NLL | selected F1 | selected AUC | selected NLL |
|---|---:|---:|---:|---:|---:|---:|
| 硬标签CE | 76.57 | .8562 | .5640 | 78.94 | .8664 | .4975 |
| C1，T2，λ=.1 | 77.89 | .8874 | .4979 | 79.33 | .8804 | .4819 |
| C1，T2，λ=.25 | 77.57 | .8708 | .5482 | 80.32 | .8844 | .5412 |
| **C1，T2，λ=.5原配置** | **78.64** | .8848 | .5377 | **80.38** | .8934 | .5417 |
| C=.1，T2，λ=.5 | 76.95 | .8746 | .4772 | 80.61 | .8980 | .4418 |
| CE + 中心化feature，β=1 | 75.96 | .8415 | .5520 | 79.79 | .8807 | .5032 |

完整精度、每折数据、两类召回见[汇总表](fit_analysis/all/mean_metrics.csv)和[逐折表](fit_analysis/all/fold_metrics.csv)。`selected`同一批开发标签同时用于选轮和报告，存在选择偏差；不能只取其中有利的一列作为泛化证明。

![四折F1变化](figures/fold_f1_changes.png)

图中每个圆点是一个素材组开发折，菱形是四折等权均值。这是折间异质性，不是独立种子重复的误差条。

### C=.1的概率收益已经传给学生，但不等同于F1收益

相对原C1/λ=.5：

| 口径 | F1差值及条件性95%区间，百分点 | NLL差值及条件性95%区间 |
|---|---:|---:|
| fixed30 | −1.70 [−4.62, +1.06] | −.0605 [−.1172, −.0055] |
| selected | +.23 [−2.25, +2.67] | −.0999 [−.1556, −.0408] |

区间来自在原四折内配对重抽素材组2000次，固定所有网络、预测和已选轮次；不包含重新训练、换种子、重新选轮或继续搜索的不确定性。NLL下降支持概率质量改善，不能直接表述为校准误差必然下降。所有区间见[paired_intervals.csv](fit_analysis/all/paired_intervals.csv)。

教师头按main新增诊断相同配方重拟合：`LogisticRegression(C=.1,tol=1e-8,max_iter=5000)`，仅用各折训练片raw+flip特征。原C1归档头采用较松求解容限；补充审计显示，重新求解C1带来的T2目标概率平均绝对差约.000006–.000014，远小于改变C带来的.0612–.0657，5544个训练视图无判决改变。该数值差异已披露，未声称非凸学生训练轨迹必然一致。见[教师头与数值审计](head_targets/README.md)。

## 2. 为什么纠错与新增错误仍会抵消？

本次同CPU、单种子结果提供了直接反例：削弱教师影响会同时减少收益与代价，未表现出只消除坏提示的效果。

| fixed30，相对CPU CE | 纠正旧错 | 新增错误 | 净多判对 | 非暴力片净多判对 |
|---|---:|---:|---:|---:|
| 原C1/λ=.5 | 57 | 37 | +20 | +4 |
| C1/λ=.1 | 44 | 34 | +10 | +4 |
| C1/λ=.25 | 47 | 37 | +10 | +8 |
| C=.1/λ=.5 | 49 | 44 | +5 | −4 |
| CE+中心化feature | 41 | 46 | −5 | −10 |

λ=.5→.1时，新增错误少了3次，但纠错也少了13次，净收益下降。这里各行覆盖同一924条开发片，每片在每种方法下只评价一次；计数合计与四折等权F1不是同一种汇总。

各自选轮后，C1/λ=.5相对CE为55次纠错、39次新错；C=.1为56/39；feature为43/35。C=.1相对C1只净多判对1片。按类别看，它净减少7次非暴力误报，同时净增加6次暴力漏报。这一取舍需要与本地输入匹配结果一起评价。完整对照见[配对错误表](fit_analysis/all/paired_error_counts.csv)、[分组及类别明细](fit_analysis/all/group_effects.csv)。

### 高置信错误依旧很少被纠正

本次fixed30 CE有46次高置信错误（`max(p,1-p)>=.95`），其中原C1教师判对32次。原KD只纠正其中3次，C=.1纠正2次，feature纠正1次。故目前看到的变化主要没有解决学生“很有把握但判错”的部分。

旧GPU归档的三种子开发诊断也有相同现象：112次CE高置信错误中教师判对75次，T2只纠正5次。此处112/75是三个种子的重复判断次数，不能解释为112/75条独立视频。

旧归档的跨组后处理诊断还发现：固定30轮T2的255次实际改判，仅23次能由拟合的整体affine logit变换重现，针对KD判决拟合的单阈值也只重现26次。它们不能充分解释多数改判；这并不证明所有后处理均无效，也不证明改判必定来自动作表征。见[预测机制诊断](prediction_mechanism/README.md)。

## 3. 梯度诊断支持什么、不支持什么

在四折固定训练minibatch上，重放原归档学生初始化及CE/KD第15、30、60轮检查点。每折8个32片批次，同一成员与翻转在各检查点和目标下复用；未更新权重。共224个批次—检查点组合，每个组合计算C1/T2、C1/T8、C=.1/T2三种目标。

**原C1/T2的224个参数梯度余弦全部为正，范围.222743–.998751。** 因此不支持把当前现象直接归因为CE/KD普遍方向冲突。

原KD检查点下，λ=.5加权KD/CE梯度范数比的均值：

| 原KD检查点 | C1/T2 | 同一参数点改用C1/T8 |
|---|---:|---:|
| 第15轮 | 1.91 | 4.72 |
| 第30轮 | 2.22 | 7.23 |
| 第60轮 | 3.24 | 14.16 |

这些比值不能理解为KD绝对梯度始终增大：T2下CE范数均值从3.373降至1.960，KD从6.259降至5.134，比例上升包含CE缩小的影响。它也不等于AdamW实际更新步长比例。

对二分类margin，单样本KD梯度的符号由学生与教师margin的相对大小决定：`sign[sigmoid(d_s/T)-sigmoid(m_t/T)]=sign(d_s-m_t)`。同一参数点与教师下，改变正温度不改变这一单样本符号，但会改变各样本大小及聚合参数方向。教师判对也可能使KD与CE在个别样本上相反；这可以是正常软监督，不能自动判为坏知识。

脚本及逐批输出：[gradient_probe.py](gradient_probe.py)、[gradient_minibatches.csv](gradient_mechanism/gradient_minibatches.csv)、[scope.json](gradient_mechanism/scope.json)。这是CPU训练态BN重放，不是历史GPU训练轨迹。

## 4. 固定学生的特征监督试验

部署结构保持原`Model(8)`：32维池化表示和原二分类头。仅训练时新增无偏置线性投影`P:32→512`，优化：

`L = CE + 1.0 * mean(1 - cosine(P h_s, stopgrad(h_t - mu_train)))`。

每折`mu_train`只由该折训练片的原图/翻转教师特征计算，两个类别共同中心化。投影增加16,384个训练参数，总优化参数35,642；部署时丢弃投影，仍为19,258参数。投影秩至多32，不恢复512个独立信息维度。

选择中心化有训练几何依据：原单位教师特征对训练均值方向的平均cos约.754–.759，一个固定共同方向即可使cosine loss降至约.24；中心化后最佳固定方向的平均cos仅.028–.051。β=1来自八个初始化训练批次的量级检查：feature/CE全学生梯度范数比均值.238，而β=.1约为.024。没有依据验证成绩挑选这些值。

这些诊断只支持一个清楚的候选设计，没有证明最优系数、最优中心化或泛化收益。本次未设置raw-feature对照，不能因结果变化单独评价中心化是否有益。教师仍用16帧112像素视图，特征支路没有消除时空输入差异。

这是受Roy Miles与Krystian Mikolajczyk（2024，*Understanding the Role of the Projector in Knowledge Distillation*，AAAI）启发的简化试验，**并非其BN+LogSum方法复现**。原文[官方PDF](https://ojs.aaai.org/index.php/AAAI/article/download/28219/28433)。训练几何、缓存均值与初始梯度见[feature_target_geometry](feature_target_geometry/README.md)。

## 5. 与本地输入匹配的衔接

继续完成已经安排的两臂：原16帧112中心裁剪教师，以及教师看到学生实际8帧64画面的配置；维持学生、分组、配对种子、T2、λ=.5。除F1外，保存NLL、两类召回、逐片纠错/新错、训练目标熵与margin分布。

有两项解释需要提前固定：

1. **教师自身F1下降并不能预言学生一定下降或上升。** 需要直接比较训练出来的学生。本轮C=.1结果已经表明教师/学生概率质量与学生分类边界收益可以分离。
2. **相同T、λ不保证相同监督尺度。** 输入匹配可能同时改变教师margin、熵和训练正确率。请用[compare_teacher_targets.py](compare_teacher_targets.py)在训练片上比较两套目标；它不使用验证目标，也不替代真实参数梯度。

Lucas Beyer、Xiaohua Zhai、Amélie Royer、Larisa Markeeva、Rohan Anil、Alexander Kolesnikov（2022，*Knowledge Distillation: A Good Teacher Is Patient and Consistent*，CVPR）支持一致视图的重要性；其§3.3明确允许同一原图裁剪后分别缩放给师生，保持内容一致但分辨率不同。[官方PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.pdf)

据此，对当前视频任务的一个后续推论是：**若严格8×64匹配效果不佳，可以只追加同8个时间位置、同视野、教师保留112像素的中间对照。** 教师应从原分辨率帧取得同一区域后缩放，不能把64像素简单上采样视为恢复细节。该论文研究图像，不能保证这项视频对照有效；当前两臂应先完整结束。

若输入匹配显示一致收益，优先补足原三个配对种子并保留CE锚点，再冻结一个配置进入既定后续评价。若没有收益，下一项较小干预可考虑预定第30轮后关闭KD、继续训练至60轮，明确关闭后CE系数；文献依据与限制见[Cho与Hariharan等的完整文献说明](literature_followup.md)。不要在一次实验中同时叠加新教师、多个权重、特征项和优化器。

## 6. 数据、实现与交付核验

- **数据是真实RLVS视频输入。** 从原始Kaggle ZIP按范围读取并仅解码924条开发片；逐成员CRC、文件尺寸、解码帧数、分辨率和取帧位置均核验。缓存保留原2000行索引，非开发行全零。未解码209片留出或其他排除片；重训loader强制使用`fold>=0`。见[data/decoded_development.csv](data/decoded_development.csv)和[pixel_scope.json](data/pixel_scope.json)。
- **新缓存经过原权重回放核验。** 四折CE30/KD30各924次预测的平均绝对概率差分别.000695/.000741，各有1次阈值附近改判。旧缓存哈希缺失，GPU bfloat16/CPU float32与解码后端影响不能分开，故不声称逐字节一致。见[input_replay_audit](input_replay_audit/README.md)。
- **24个学生严格配对。** 同折初始权重、完整batch/flip随机流、输入、分组、代码与运行环境哈希一致。canonical学生均19,258参数；投影独立计数。见[pairing_checks.csv](fit_analysis/all/pairing_checks.csv)。
- **交付权重可重现保存预测。** 24个`best.pt`严格载入原学生、不加投影、不再次重估BN，5544个clip–model预测最大绝对差为1.11e−16，argmax差为0。见[checkpoint_delivery_audit](checkpoint_delivery_audit/README.md)。
- **归档范围明确。** 每个运行交付`best.pt`与raw `epoch_30.pt`、七档逐片预测、曲线、配置和成员。feature另有best/last投影。`best.pt`已经BN重估；raw epoch30若要复现记录指标，需先按训练片重估BN。未声称其他epoch或`last.pt`均已发布。
- 本轮未改主线架构、原预测或原权重。没有运行1轮工程试验并当作正式成绩，也没有把旧三种子判断当作新独立样本。

## 7. 入口

| 目的 | 入口 |
|---|---|
| 复算24模型指标、区间、错误分解 | [fit_analysis/aggregate.py](fit_analysis/aggregate.py) |
| 训练定义与损失语义 | [training_extension/README.md](training_extension/README.md) |
| 实验前设置及追加条件 | [protocol.md](protocol.md) |
| 分步复现，包括重建输入与重训 | [REPRODUCING.md](REPRODUCING.md) |
| 原始论文、方法条件与适用边界 | [literature_followup.md](literature_followup.md) |
| 全文件大小与内容哈希 | [artifact_manifest.csv](artifact_manifest.csv) |

最短数表复算从仓库根目录运行，不需要视频：

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/fit_analysis/aggregate.py \
  --repo . --cloud-root experiments/video_kd_pilot/cloud_followup_20261206 \
  --output /tmp/kd_recomputed --stage all
```

Python需安装PyTorch及常规科学计算依赖；新输出目录避免覆盖归档。完整运行版本见[environment.json](environment.json)。
