# 创新定位：本轮独立评估

核对基线：`0e2588034982ef5a81ad232a0d00b74a02bcce4a`。读取本轮框架、四组 README、固定预测复核及 SHL 正交结果；未沿用旧评审意见，未修改仓库。

## 判断与最紧凑主张

**可成立的是多模态评价诊断的实证贡献；“相关窗口抬高成绩”“模型借助伴随模态”“条件改变可能改排名”本身均不足以承担创新。** Dehghani 等已说明窗口处理的表观收益依赖验证方式[1]；Hessel 与 Lee 已用固定模型诊断区分单模态贡献与跨模态交互[2]；Niu 等已通过反事实推断分离语言偏置[3]；Makino 等则说明有限样本的偶然相关也可造成模态利用不足[4]。这些研究构成概念前提；不能从本次检索据此宣称首创。

最紧凑主张是：**“在所研究的学习器与平台构成下，伴随音频的复用条件会改变加速度单位处理的相对收益，并可改变排名；此效应不保证跨学习器、跨平台或跨数据集成立。”** 增量在于把可核验的单位表示、同一目标窗的配对输入置换、处理收益的差分之差，以及新录制上的选择后果连成证据链。这里识别的是性能指标上的交互，不能直接等同于模型内部非加性的跨模态机制[2]。

证据支持程度应分层：ExtraSensory 的差异收益比普遍反转更稳固，128 树的反转主要见于 iPhone，平台标准化 RBF 则两方案预测相同。外层另段选择比同段选择高 2.12 点，但比固定 g 仅高 0.19 点且区间跨零，因此它支持以新录制为目标时同段选择的实际代价，尚不支持优于物理基准的通用选模方法。SHL 新正交实验中，六列 Wi-Fi 对 RMS 相对收益的影响随 GPS 条件从 −0.93 变为 +2.18 点，但 RMS 四格均劣；这恰好区分“差异收益”与“排名反转”。530 个异源邻秒中 525 个全 AP 原始内容相同，还要求区分来源不同与有效输入不同。

## 一个有针对性的败证实验

**若要进一步声称“训练见过该音频本身导致效应”，须固定背景音频与全部加速度训练行，仅随机切换目标配对参照窗的 A/B 音频，再用完全相同的 A/B 测试输入交叉评分。** 两单位分别拟合，音频帧预算、标签和目标窗相同；按录制独立分配并互补交换，使物理块内容在已见/未见状态均出现。预先锁定原差异收益对比和可忽略效应界限。现有三轮换已平衡物理测试块，不能把普通 A/B 交叉再报为新设计；此处新增的是冻结全局背景、隔离参照音频暴露。若交互消失或足够精确地落入可忽略区间，应撤回暴露机制解释；区间过宽只说明未决。若论文只保留上述条件性输入置换主张，这项机制实验不应被当作额外发表门槛。

## 最接近的四篇英文一手研究

1. **Akbar Dehghani, Omid Sarbishei, Tristan Glatard, and Emad Shihab. (2019).** A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors. *Sensors*, **19**(22), 5026. DOI: [10.3390/s19225026](https://doi.org/10.3390/s19225026). [出版社正文](https://www.mdpi.com/1424-8220/19/22/5026) · [出版社原文 PDF](https://www.mdpi.com/1424-8220/19/22/5026/pdf)。最接近处：窗口方法收益依赖评价划分；不能将这层发现作为新增理论。

2. **Jack Hessel and Lillian Lee. (2020).** Does my multimodal model learn cross-modal interactions? It’s harder to tell than you might think! *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 861–877. DOI: [10.18653/v1/2020.emnlp-main.62](https://doi.org/10.18653/v1/2020.emnlp-main.62). [ACL 原文 PDF](https://aclanthology.org/2020.emnlp-main.62.pdf)。最接近处：固定已训练模型的干预式诊断；性能改进不能直接证明跨模态特征交互。本研究应将“差异收益”限定为评价量。

3. **Yulei Niu, Kaihua Tang, Hanwang Zhang, Zhiwu Lu, Xian-Sheng Hua, and Ji-Rong Wen. (2021).** Counterfactual VQA: A Cause-Effect Look at Language Bias. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 12700–12710（按 CVF 官方条目）. DOI: [10.1109/CVPR46437.2021.01251](https://doi.org/10.1109/CVPR46437.2021.01251). [CVF 官方条目](https://openaccess.thecvf.com/content/CVPR2021/html/Niu_Counterfactual_VQA_A_Cause-Effect_Look_at_Language_Bias_CVPR_2021_paper.html) · [CVF 原文 PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Niu_Counterfactual_VQA_A_Cause-Effect_Look_at_Language_Bias_CVPR_2021_paper.pdf)。最接近处：伴随模态的偏置与反事实效应分解；本研究新增的是可追踪录制复用下另一模态的预处理选择问题。

4. **Taro Makino, Yixin Wang, Krzysztof J. Geras, and Kyunghyun Cho. (2023).** Detecting incidental correlation in multimodal learning via latent variable modeling. *Transactions on Machine Learning Research*, August 2023. [期刊条目](https://openreview.net/forum?id=QoRo9QmOAr) · [期刊原文 PDF](https://openreview.net/pdf?id=QoRo9QmOAr) · [作者发表记录](https://taromakino.github.io/publications/)。最接近处：即使没有预设系统性数据偏置，有限样本仍会产生偶然相关和模态利用不足；本研究的来源追踪不能被升级为排除了全部相关性路径。

元数据按出版社、ACL/CVF、TMLR 原稿和作者记录核对。部分 PDF 直接打开受站点访问限制，但所列是官方提供的原文地址；不将搜索引擎抓取日期当作发表年份。

## 本轮数据依据

- 仓库 `studies/imu_next/paper_outline_zh.md` 及 `fixed_train_audio_20261202`、`fixed_audio_learners_20261203`、`outer_record_choice_20261203`、`shl_natural_context_20261203` 的 README。
- [本轮固定预测独立报告](../fixed_context/REVIEW.md)：平台异质性、六类敏感性、已保存预测独立复算。
- [SHL 交叉表](../shl/results/rank_effects.csv)、[Wi-Fi 单路效应](../shl/results/wifi_only_effects.csv)：GPS × Wi-Fi 正交训练结果；[输入内容核查](../shl/results/input_identity.csv)的 `equidistant_other_anchor` 行给出 530 个目标、0 个同来源、525 个全 AP 原始内容相同。本文读取该审计输出，未另行重复原始 AP 比较。
- +2.12/+0.19 与区间在定位初稿中据当前基线的外层实验 README 核对；本次合并另附[独立选择复算](../selection/REVIEW.md)，不将二次阅读表述为另一套独立选择实验。
