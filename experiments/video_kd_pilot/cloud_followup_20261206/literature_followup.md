# 固定学生的 KD 文献补充与实验边界

日期：2026-12-06。范围：本科论文线，保留原 `Model(8)`、8 × 64 × 64 输入、19,258 个部署参数及原二分类头。本说明服务于有限、可解释的后续实验，不预设 KD 必须产生正收益。

## 结论与当前证据

同一 CPU 环境下的四折、60 轮 CE / λ=0.1 / 0.25 / 0.5 是配对锚点。随后按预定方案完成八个实际模型：四折教师头 C=0.1、T=2、λ=0.5，以及四折 CE+β=1 的训练均值中心化 feature KD。每条新增支路单独改变监督设置，保留原学生、训练预算和评估规则。本地师生输入匹配是另一项干预。24个模型结果见[总报告](README.md)：降低λ和本次feature未稳定胜过原KD；C=.1改善学生NLL，F1口径不稳定。本文件重点保留实验设计的文献依据及边界。

已复核 [梯度逐批结果](gradient_mechanism/gradient_minibatches.csv) 与 [探针范围](gradient_mechanism/scope.json)：**原教师头 C=1、T=2 条件下，224 个 batch/checkpoint 组合的全参数 CE–KD 梯度余弦全部大于零，范围为 0.222743–0.998751。当前证据不支持“方向冲突普遍存在”。** 224 个组合来自四折、每折八个固定 batch、初始化及 CE/KD 各三个存档检查点。这是 CPU float32、train-mode BN 的回放探针，不是原 GPU 训练全过程的梯度日志。

该结论限定于 `C1_T2`，不能扩成所有温度/教师头设置。逐样本 logit 梯度反向也不等于整个 batch 的参数梯度反向。梯度范数较大本身不证明有害；本轮同环境降低λ未稳定改善F1，**不支持把“KD强度过强”直接写成已确证根因**。DOT在这里提供分析动机，不能代替本项目证据。

## 按预定方案完成的两条新增支路

| 支路 | 固定设置 | 要检验的问题 | 解释边界 |
|---|---|---|---|
| 教师头 C=0.1 | 各训练折仅用原冻结 R3D-18 的 raw/flip 特征拟合 LogisticRegression(C=0.1, tol=1e-8, max_iter=5000)；T=2、λ=0.5；四折各一个学生 | 改变教师头正则化及输出分布，是否改善学生学习 | 不是 AID 的学生反馈式教师适配，也不是输入匹配；不能预设教师更适合或学生更好 |
| 中心化 feature | CE 系数 1、logit 系数 0、feature 系数 β=1；训练专用无偏置 Linear(32,512)；四折各一个学生 | 去除教师特征的共同方向后，片段间表征差异能否提供有用监督 | 是文献启发的简化实验，**不是 Miles 等的 BN+LogSum 复现**；仍使用教师原有 16 帧/112 像素视图 |

中心化目标在每折独立构造：先对该折**训练片的 raw/flip 原始 512 维特征等权取一个全局均值** μ_train，再用 `h_t − μ_train` 作为 cosine loss 的目标。禁止使用该折验证片、锁定留出集，或按类别分别减均值。训练目标为 `CE + mean[1 − cosine(P h_s, h_t − μ_train)]`，教师目标 detached；cosine 内部进行向量归一化。分类头仍直接读取原学生特征，推理时移除 projector。

这一预定来自训练数据诊断：[特征几何说明](feature_target_geometry/README.md) 显示，原归一化教师目标与最佳共同方向的平均 cosine 为 0.755–0.759，减训练均值后降至 0.028–0.051。这支持去除容易拟合的共同方向，但不证明剩余方向都与暴力识别相关。按 [初始化梯度摘要](feature_target_geometry/initial_gradient_summary.csv)，四折各前两个实际训练 batch（共八个、零优化步）中，β=1 时中心化 feature 的全学生梯度范数平均为 CE 的 0.238，范围 0.158–0.332。**β=1 仅按训练目标几何与初始梯度量级预定，没有读取验证性能选系数；该比值不代表后续训练过程或泛化效果。** 教师头拟合范围见 [目标来源记录](head_targets/provenance.json)。

## 四篇主要原始论文

### 1. 后期停止 KD：Cho 与 Hariharan，ICCV 2019

**完整引用：** Jang Hyun Cho and Bharath Hariharan. 2019. *On the Efficacy of Knowledge Distillation*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV).

- [官方 PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.pdf)
- [作者版 PDF](https://arxiv.org/pdf/1910.01348)

**已读方法与条件：** §5.3、Table 3。作者发现部分 ImageNet 设置中 KD 初期有益、后期有害，于是停止 KD 项，继续 CE 训练，称为 ESKD。它不同于提前结束学生训练，也不同于提前停止教师训练。实验使用 CIFAR10/ImageNet 和 ResNet 等网络；主要设置为 T=4、SGD，损失写作 `α CE + (1−α) KD`、α=0.9，即 KD 系数为 0.1。ResNet34→ResNet18 的 ImageNet top-1 error 为全程 KD 30.79%、ESKD 29.16%、CE 基线 30.24%。

**本项目用途与边界：** 支持未来增加一个预先固定停用时点的对照，例如在 60 轮预算中前 30 轮使用 KD、后 30 轮关闭；目前它未列入上述八个新增模型，30 轮也不是文献给出的最佳值。按当前扩展实现，关闭 KD 后保持原声明的 CE 系数，避免隐含改变其尺度。论文结果不保证小数据二分类收益，也不能据此宣布 λ=0.1 最优。注意其 α 与仓库 λ 的定义方向相反。

### 2. 分类器前的单层表征：Miles 与 Mikolajczyk，AAAI 2024

**完整引用：** Roy Miles and Krystian Mikolajczyk. 2024. *Understanding the Role of the Projector in Knowledge Distillation*. Proceedings of the AAAI Conference on Artificial Intelligence, 38(5): 4233–4241. DOI: 10.1609/aaai.v38i5.28219.

- [官方 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/28219/28433)
- [作者版 PDF](https://arxiv.org/pdf/2303.11098)
- [作者代码](https://github.com/roymiles/Simple-Recipe-Distillation)

**已读方法与条件：** 方法部分、Eq. 11–12 及 projector/归一化消融。原方法蒸馏分类器前表征，组合线性 projector、无仿射 BatchNorm（ε=0.0001）与 LogSum 距离，并与任务损失共同训练。LogSum 的平滑指数消融偏好 4–5。作者观察到更复杂 projector 可能学到与学生 backbone 脱节的表示，因此采用线性映射。验证包括 CIFAR100、ImageNet、COCO；其“数据高效”实验仍是 ImageNet 规模。

**本项目用途与边界：** 本轮候选是学生 32 维 pooled feature 经训练专用、无偏置 Linear(32,512)，与减去该折训练均值的教师 512 维特征计算 `mean(1−cosine)`，以 β=1 与 CE 联合训练，同时保留原学生分类头。具体训练均值与系数依据见前节；它是受文献启发的简化对照，**不是 BN+LogSum 原方法复现**。projector 增加 16,384 个训练参数，部署时丢弃，部署学生仍为 19,258 参数；其输出秩至多 32，不能恢复 512 个独立信息维度。

二分类输出只有一个独立 margin，特征支路可检验输出压缩是否遗漏了可转移信息；但教师特征也可能含背景偏差和任务无关信息。小 batch 不宜机械套用原文 BN 结论。当前缓存仍是教师原有 16 帧/112 像素视图，**中心化 feature 支路不解决输入不匹配**。这次只比较 CE+feature，不叠加 logit KD。

### 3. 优化关系的反向证据：Zhao 等，ICCV 2023

**完整引用：** Borui Zhao, Quan Cui, Renjie Song, and Jiajun Liang. 2023. *DOT: A Distillation-Oriented Trainer*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 6189–6198.

- [官方 PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhao_DOT_A_Distillation-Oriented_Trainer_ICCV_2023_paper.pdf)
- [作者版全文](https://arxiv.org/html/2307.08436v1)

**已读方法与条件：** §4、Eq. 4–5、§5.1。DOT 为 CE/KD 分别计算梯度并维护两个动量缓冲；CE 使用 μ−Δ，KD 使用 μ+Δ，最后相加更新。它主动增强 KD 的长期影响。原实验为 CIFAR100、Tiny-ImageNet、ImageNet，采用 SGD、μ=0.9；CIFAR100 的 Δ 约 0.05–0.075，Tiny-ImageNet 为 0.075，ImageNet 为 0.09。

**本项目用途与边界：** 说明文献并不支持“KD 权重越小越好”的统一结论，也支持区分梯度大小与方向。当前 C1_T2 探针没有出现 batch 参数梯度负余弦，因此不能把 DOT 的问题描述移植成本项目故障诊断。完整引入 DOT 会改变当前 AdamW 训练行为；本轮仅将其作为分析依据，没有换训练器。

### 4. 教师适应学生：Qian 等，ICCV 2025

**完整引用：** Chengyao Qian, Trung Le, and Mehrtash Harandi. 2025. *A Good Teacher Adapts Their Knowledge for Distillation*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 1239–1248.

- [官方 PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Qian_A_Good_Teacher_Adapts_Their_Knowledge_for_Distillation_ICCV_2025_paper.pdf)

**已读方法与条件：** Algorithm 1、教师微调步骤与实验设置。AID 先获得 CE 学生并冻结它，通过 CE 与师生 KD 项微调教师，再冻结适配后的教师，从头训练学生。其关注点是类内输出分布与学生的适配。CIFAR100 使用 T=4、β=1、batch size 64；教师微调 10–30 轮、初始学习率 0.005，学生训练 240 轮；另有 Oxford-IIT Pet 与 ImageNet 实验。

**本项目用途与边界：** 若简单干预仍无收益，可考虑仅在冻结 R3D 特征上适配二分类线性头，保持学生推理结构。该 head-only 方案是 AID 启发的变体，不是原文复现，也不等于仅调整逻辑回归的 C 或蒸馏温度。必须只使用当前训练折及其 CE 学生；训练集过拟合的学生可能使教师损失有效信息。教师目标也发生变化，解释成本高于权重/停用/单层 feature，故暂列后续。

## 输入匹配的补充依据：Beyer 等，CVPR 2022

**完整引用：** Lucas Beyer, Xiaohua Zhai, Amélie Royer, Larisa Markeeva, Rohan Anil, and Alexander Kolesnikov. 2022. *Knowledge Distillation: A Good Teacher Is Patient and Consistent*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).

- [官方 PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Beyer_Knowledge_Distillation_A_Good_Teacher_Is_Patient_and_Consistent_CVPR_2022_paper.pdf)

**原文条件：** §3.1 强调师生看到一致的样本视图；§3.3 特别说明，可以从同一原始高分辨率图像先裁取同一区域，再分别 resize 给师生，因而**不同输入分辨率仍可满足视图一致性**。这是图像分类蒸馏实验的结论，不能直接等同于视频中不同帧数、运动信息或低分辨率损失的结论。

**本项目的条件推论：** 先等待本地两臂完成，不新增大网格。若严格 8 帧/64 像素匹配效果不佳，不宜直接否定内容一致性；后续可考虑一个中间对照：师生使用学生的同八个采样时间点、同一视野，教师保留 112 像素输入，学生维持 64 像素。应从原视频的相应帧、同一区域分别 resize；把既有 64 像素缓存放大到 112 像素不能恢复已丢失的信息。该设置只检验从图像一致性方法推导到视频的假设，不是原文对本任务的收益保证。

同时使用 [教师目标比较脚本](compare_teacher_targets.py) 描述匹配前后各折训练目标的 margin、熵、置信度与类内相关。固定 T、λ 不保证监督梯度尺度相同；输入匹配改变目标后，即使学生改善，也不能把全部收益独占归因于内容对齐。现有 [C=1 与 C=0.1 的实测示例](teacher_target_comparison/README.md) 仅演示这种目标变化的检查方法，不替代本地匹配两臂的目标比较。

## 实验解释约束

- 以当前同环境、同数据顺序的 CE 锚点比较，不能把新 CPU 结果与既有 CUDA/bfloat16 结果当作严格配对差异。
- λ 沿用仓库凸组合 `(1−λ)CE + λ KD`；加性系数或停用后 CE 尺度不同的方案必须另行声明。
- feature 实现可运行不等于已经证实收益；详见 [训练扩展说明](training_extension/README.md)。
- 教师判对、梯度范数大、逐样本反向、batch 梯度反向分别回答不同问题，任何一项单独出现都不足以证明有害知识迁移。
- 本轮全部后续选择应限于开发集；文献为实验提供可检验的假设，不替代分组评估、随机种子复核及明确的阴性结果报告。
