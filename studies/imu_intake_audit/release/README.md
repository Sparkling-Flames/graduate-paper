# 实际发布文件中的量纲和通道语义

## 一个真实的穿戴文件单位标错案例

AIDLAB 的胸戴运动数据提供同名 v2 和 v3 的 180 对 EDF。逐文件读取三轴加速度头，旧版 180/180 均标成微伏（uV），新版 180/180 均为 g，物理量程也从 ±200 改为 ±8。按各自 EDF 标定线性解码，对齐 518,300 个三轴时刻，所有轴的最大绝对差为 1.43×10⁻¹⁴。现象是量纲标签错误，同一段运动的物理数值在浮点精度内相符。旧包 readme 和预览代码列出信号名，却没有给出换算单位，新版随包清理说明明确给出了 g。逐份旧文件的加速度模长中位数范围 0.940–1.115，也与其保留重力相符。用更正的版本说明可覆盖全部记录。这些是加速度和姿态四元数记录，双传感器单位核验没有可直接使用的实测角速度。未核查该错误造成的第三方发表或部署后果。[作者原论文](https://doi.org/10.3390/s24123891) · [作者发布说明及两个下载入口](https://huggingface.co/datasets/aidlab-wearables/AIDLAB-HAR) · [180 对文件结果](aidlab_pairs.csv)

## 一个去重力张量实际丢失通道名称的案例

Ready-to-Use Preprocessed HAR Datasets 的 UCI 测试张量本身只有形状和数值类型等 NPY 信息。发布卡称它是 UCI-HAR 风格数组，未列九列的名称、顺序和单位。逐列与 UCI 官方 test split 对照后，全部 2,947 个窗口的全部 3,394,944 个数都与来源文件转为 float32 的结果相等。九列依次是三轴去重力加速度（g）、三轴角速度（rad/s）、三轴总加速度（g）。在手头只有该张量和数据卡的接入情形中，加速度两组三轴的位置也需要确定。我们利用原始命名文件完成了独立辨认；下面的波形试验以已经辨认的通道顺序为前提。[第三方发行卡](https://huggingface.co/datasets/shenjianmozhu/preprocessed-har-datasets) · [原发布的信号说明](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [逐列匹配](uci_channels.csv)

在相邻 128 点窗之间，只有全部九列的 64 点重叠区逐点相等时才去重连接。所得 257 段最长 30.72 秒。冻结的主方案要求 96 秒，合格 0 段。针对短记录的 12/24 秒补充试验沿用之前已用的时长、三秒窗和 UCI 源模型，取每个可连接片段开头，原生 g 不造 SI 副本。计数单位是同一份张量内的片段。

| 来源可核的原生 g | 涉及人数 | 给全体片段强制判断 | 单路加速度树判对 | 双路树判对 | 原比值判对 | 去均值比值判对 | 使用随包总加速度与体加速度之差判对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开头 12 秒 | 9 | 184 | 183 | 184 | 184 | 184 | 184 |
| 开头 24 秒 | 5 | 19 | 19 | 19 | 19 | 19 | 19 |

重力对照使用总加速度减体加速度，再用片段的重力模长中位数与 g、SI 的对数中点比较。184 段中的 104 段来自 5 位受试者，他们的编号也出现在 DAGHAR/UCI 源训练清单。余下 4 人 80 段中原比值、去均值、双路树和重力均全对，单路树判对 79 段。这是可以由原文件确认的真实导出短板，不能当作新设备验证，或用全 g 数据估计 SI 误放大率。值得用系统快速发现字段缺失，也应优先利用包内的物理参照。[重连清单](uci_runs.csv) · [原生逐段判定](uci_run_decisions.csv)

## 让数据字典精确到视图，DAGHAR 的同一列名有不同含义

DAGHAR 的论文正文在描述采集数据时将 UCI、KuHar 并称为仅有 body acceleration。表 6 又明确写出 UCI 的 standardized view 进行了 g→SI、重力移除，KuHar 在这两步均未打勾。我们直接查实际发放的 baseline/standardized 两视图及 HAPT 原录制，确认了使用者应采用的解释。[论文和表 6](https://doi.org/10.1038/s41597-024-03951-4) · [官方发布档](https://zenodo.org/records/13987073) · [HAPT 来源](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)

| 数据及视图 | 实际坐/站窗数 | 三轴窗均值向量长度的中位数 |
| --- | ---: | ---: |
| UCI baseline | 1,380 | 1.0280 g |
| UCI standardized | 1,380 | 0.00963 m/s² |
| KuHar baseline | 652 | 0.01585 m/s² |
| KuHar standardized | 656 | 0.01594 m/s² |

UCI baseline 全部 3,450 窗的首个加速度三元组与 HAPT 原始文件给定行吻合，最大绝对差 1.12×10⁻¹⁶，共涉及 61 个源文件。原始包将该流定义为保留重力的加速度。UCI baseline 的全部坐/站窗均值模长在 0.942–1.046 g；将它们当作已去重力的六轴输入会违背方法前提。KuHar 的坐/站窗则在两个视图里都接近零。该例支持“按发布版本、数据源、处理视图区分通道”，论文已公开两视图的单位异质性，不能据此断言存在未披露的错误换算或原分类成绩受损。[逐坐站结果](daghar_sit_stand.csv) · [各活动和分割](daghar_activities.csv) · [原始首点比对](daghar_sources.csv)

## 复算

从[设计记录](protocol.md)可追溯入选和比较口径。复算目录需要官方下载的 UCI-HAR 外层 ZIP、HAPT 原始包和 DAGHAR 的 baseline、standardized v2 两个包。文件命名见以下脚本。AIDLAB 的两个公开 ZIP 分别在本地命名为 v2.zip、v3.zip。第三方测试张量取自[修订 cc6218b 的实际 NPY](https://huggingface.co/datasets/shenjianmozhu/preprocessed-har-datasets/resolve/cc6218b/datasets/uci/x_test.npy)。只保存派生数值和对照结果。

给定存放上述数据的 DATA 以及存放 AIDLAB 两份 ZIP 的 AIDLAB 目录，可在本目录运行：

```text
python -B aidlab.py AIDLAB
python -B daghar.py DATA
python -B uci_array.py DATA path/to/x_test.npy
```
