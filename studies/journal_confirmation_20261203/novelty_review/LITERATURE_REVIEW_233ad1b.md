# 期刊创新性文献审查报告：共享伴随信号、选择性预处理与录制级模型选择

## 总体裁决

**三项所谓“创新”并不是三个同等层级、彼此独立的方法创新。最合理的学术重构是：合并创新一与创新二，形成一个“针对竞争性预处理方案的配对伴随信号审计”贡献；创新三独立形成一个“从验证偏差到外层选择后果”的评价贡献。**

经过对近三年文献，尤其是 2024–2026 年多模态诊断、数据泄漏、预处理评估与模型选择研究的检索，以及对固定 GitHub 提交 `233ad1b` 中可读取实验记录的核查，我的裁决如下：

| 原主张 | 裁决 | 最准确的学术性质 | 新颖性风险 |
|---|---|---|---|
| **创新一：逐路替换伴随信号，分别测两种预处理得到多少增益** | **成立，但必须缩窄表述** | **方法迁移型贡献 + 实证方法贡献** | 中等。模态遮挡、置换、替换已经大量存在；真正的新意在“诊断对象是两套竞争性预处理方案的相对评价”，而不是“测模态贡献”本身 |
| **创新二：利用测试输入完全不变的平台定位训练端效应** | **部分成立，不建议单列为第二个方法创新** | **很好的负对照/机制定位实验** | 较高。训练数据干预、负对照、domain harmonization 都有成熟思想；其价值主要是使创新一的解释更可信 |
| **创新三：完整留出新录制，实测验证协议是否让研究者选错预处理** | **成立，但方法组件本身不新** | **评价方法学贡献 + 实证贡献** | 中等偏高。nested/grouped CV、预处理泄漏与模型选择偏差均已有大量工作；可守住的是“差异收益→候选排名→真实外层代价”这一完整链条以及正反案例 |

因此，我建议论文的两项主贡献改写为：

> **贡献 A：对竞争性预处理方案进行配对伴随信号审计。**  
> 不再问“音频有没有用”，而问“同一伴随信号是否给两个预处理候选带来不同程度的收益，并因此改变我们对预处理的相对评价”。

> **贡献 B：将这种相对评价差异兑现到录制级外层选择后果。**  
> 不再把验证分数变高或排名翻转本身当作终点，而是直接测量：如果研究者根据这种验证结果选择预处理，在完整未参与选择的新录制上究竟损失多少；同时保留 OPPORTUNITY 这种“分数明显膨胀但选择没有错”的反例。

**这两项合在一起，是目前最有希望形成论文辨识度的框架。** “单位”则提供一个有独立物理语义真值的、非常好的研究载体，但“单位换算”本身不再需要承担全部创新压力。

我没有找到一篇论文同时完成以下完整组合：**固定目标窗口和各自训练好的两套预处理模型→替换真实伴随块→分别量化两个候选的增益→以增益差解释预处理排名→再在完整未参与选择的新录制上实测选择后果。** 但是，**检索不到不能证明首次**；而且这个组合中的每个组成思想都有明确先例，所以论文必须把新意落在**问题定义、组合方式、控制设计和得到的新结论**上，而不能写成“首次提出输入替换”“首次发现验证偏差”之类的绝对首创。

---

## 仓库证据核验与当前研究边界

本轮通过 GitHub Web 直接读取了固定提交 **`233ad1bf84766678934a21a7d7e8b3f08b7c8fea`** 中的研究记录，而不是依据之前的助手总结。仓库中的复盘明确标记了哪些分析属于事后分析，并记录了 ExtraSensory、MotionSense 与 SHL 的重新计算和输入重放。citeturn562219view0turn790126view0

### 创新一的仓库证据是成立的

固定提交中，ExtraSensory 对同一批 **55 人、618 段录制、1,236 个测试窗**进行测试端伴随音频替换。两个预处理方案分别训练自己的模型，随后保持测试加速度、标签与纬度不变，只在同一录制的三个真实音频块中切换“训练已经见过的块”和“训练未见过的块”。仓库记录的增益分别为：

- 8 棵 ExtraTrees：发布尺度 +33.38，统一 g +26.44，差 **6.94**；
- 128 棵 ExtraTrees：+24.15 与 +19.47，差 **4.68**；
- 全局标准化 RBF：+7.17 与 +5.56，差 **1.60**；
- 按平台标准化 RBF：两者均 +5.89，差 **0**。citeturn562219view0turn790126view0

最重要的是最后一行：**音频仍显著提高识别成绩，但没有改变两种单位方案之间的差异。** 因而实验能够把“模态对任务有用”与“模态改变预处理方案的相对评价”区分开。这一点比单独展示一次排名翻转更有研究价值。citeturn562219view0

此前的 hidden-record audit 还表明，在该第三方处理流程中，4,144 行完整模型输入并没有整行重复，但 52 项共享音频摘要可以精确恢复 **1,036/1,036 个录制组**；随机按行划分时，训练和测试共享大量录制，而录制级划分则消除了这种跨边界关系。这一现象属于**该具体流程中的录制来源结构**，不能泛化成“重复音频一定是泄漏”。citeturn261218view0

### 创新二确实提供了一个干净的机制排除

固定提交中的原始输入重放确认：iPhone 原本就是 g，因此在比较“发布尺度”和“统一 g”时，**32 位 iPhone 用户的 820 个测试窗在同一音频条件下，119 项测试输入逐项相同**；改变的是 Android 训练数据。128 棵树在这些 iPhone 窗上，从未见音频时统一 g **+2.01 点**，变为训练见过音频时统一 g **−4.08 点**。因此在这个子组里，“测试样本本身被数值换算”可以排除；观察到的差异来自训练得到的模型发生变化。citeturn790126view0turn790126view1

这个结果非常有价值，但它证明的是：

> **选择性修改一个训练子群的预处理，可以改变另一个未被修改测试子群的预测。**

它并没有证明具体的内部因果路径，也没有证明模型是通过“平台身份”完成这种改变。仓库本身也明确指出，模型内部究竟利用什么特征仍需另行检验。citeturn790126view0

MotionSense 的受控实验则在另一采集中观察到类似的“熟悉伴随信号给两套处理增加不同分数”的现象，但单位混排与姿态复用是人为设计的受控条件，因此它支持**机制可迁移性**，而不是证明另一份自然数据也存在相同问题。citeturn286593view0turn790126view0

SHL 则非常有价值地给出了**负边界**：Wi-Fi 本身可以为识别带来约 29–33 个宏 F1 点，但相邻两次日志更新中 **527/530** 的六字段实际相同，固定模型后替换也没有改变这 530 个目标的预测。也就是说，“来源标识变了”“模型输入变了”“预测变了”必须逐层区分。citeturn790126view1turn790126view2

### 创新三中，ExtraSensory 的外层结果已经足够明确

仓库独立复算的外层选择结果为：

- 同录制验证三折都选择发布尺度，外层 macro-F1 **36.13%**；
- 固定统一 g：**38.06%**；
- 另录制验证选择 RMS/g/g：**38.25%**。citeturn261218view4

因此，另录制选择相对同录制选择提高 **2.12 个百分点**，但固定 g 已经取得其中约 **1.93 点**；另录制选择相对固定 g 只有 **+0.19 点**，区间跨零。若把候选缩减为发布尺度和 g 两个方案，另录制验证三折都会选择 g，与固定 g 完全相同。citeturn261218view4

这意味着论文可以有力主张：

> **验证安排能够让研究者对预处理做出不同选择，并在完整新录制上产生实际代价。**

但不能主张：

> **我们提出的自适应选择方法优于可靠的固定物理单位处理。**

这两句话的学术含义完全不同。

你指定的 `studies/opportunity_rank_20261203/README.md` 在当前 Web 工具下返回不可访问，因此**本报告没有把你给出的 OPPORTUNITY 精确数字标记为“本轮独立复核”**。其作为预先写定负案例的设计价值仍可讨论，但正式投稿前应把这一路固定提交重新置于可公开读取状态，或在论文的复现实验包中重新生成其结果文件。

---

## 近邻文献：逐篇实际做了什么，以及对三项创新的威胁程度

下面将文献分成三类：**直接威胁新颖性的近邻、可迁移方法先例、HAR/评价背景**。重点放在 2024–2026 年。

| 文献 | 我实际核查的内容 | 论文真正做了什么 | 对你们的威胁 |
|---|---|---|---|
| **★ Hamza-Cherif & Settouti, 2026, “Leakage-Free Multimodal Depression Screening: Controlled Evaluation of Text, Facial Behavior, and Prosodic Fusion”, Bioengineering 13(9):1009, DOI 10.3390/bioengineering13091009** | 阅读官方全文的摘要、方法、实验、模态分析、外部评估和局限 | 在 DAIC-WOZ 上按参与者划分，专门构造有泄漏与无泄漏协议，比较文本/视觉/语音融合；使用 grouped permutation、SHAP/LIME 分析模态贡献；故意泄漏的 MixUp 可抬高 macro-F1 约 27–33 点，并指出协议可改变绝对表现和比较结论。citeturn940169search2 | **创新一的强近邻。** 它已经把“模态贡献分析 + 泄漏控制 + 比较结论变化”放在同一研究中。你们不能声称首次通过模态干预分析评价偏差。差异在于它比较融合配置/模型，而你们比较的是**同一任务下两个竞争预处理候选从同一真实伴随信号得到的差异收益**。 [官方全文](https://www.mdpi.com/2306-5354/13/9/1009) |
| **★ Gapp et al., 2025/2026, “What are you looking at? Modality contribution in multimodal medical deep learning”, International Journal of Computer Assisted Radiology and Surgery 21:507–517, DOI 10.1007/s11548-025-03523-w** | 阅读开放全文的摘要、方法属性、实验结论与局限讨论 | 提出黑盒 occlusion-based modality contribution 指标，通过遮挡某一模态测量模型输出变化，并在三个医学多模态任务中量化各模态贡献、发现 unimodal collapse；作者强调该指标是模型无关和性能无关的。citeturn940169search1 | **直接否定“替换/遮挡模态来量化贡献本身是新方法”。** 你们的增量只能放在“把这种诊断迁移到**两套预处理模型的相对评价**，使用真实同录制块而非人工 mask，并计算候选间增益差”。 [官方全文](https://link.springer.com/article/10.1007/s11548-025-03523-w) |
| **★ Tschalzev, Marton, Lüdtke, Bartelt & Stuckenschmidt, 2024, “A Data-Centric Perspective on Evaluating Machine Learning Models for Tabular Data”, NeurIPS 2024 Datasets & Benchmarks, DOI 10.52202/079017-3039** | 阅读 NeurIPS 官方 PDF 的摘要、引言、贡献、评测设计与主要结果 | 在 10 个真实 Kaggle 数据集上实现专家级预处理/特征工程，对比多种模型与 HPO；发现加入更真实的 preprocessing 后**模型排名会显著变化**、模型差距缩小，并强调评估不应脱离真实数据处理。citeturn940169search0turn940169search3turn940169search4 | **创新三的重要威胁。** “预处理会改变模型排名/评估结论”绝不新。你们不同之处在于研究**验证来源结构如何改变预处理候选自身的排名，并测量外层录制选择代价**。 [NeurIPS官方PDF](https://papers.nips.cc/paper_files/paper/2024/file/ae00e5ce7142d02e30a8235ede1ec6fc-Paper-Datasets_and_Benchmarks_Track.pdf) |
| **★ Crucitti & Mosquera Orgueira, 2026, “Train–test splits matter more for evaluation than for performance”, Journal of Cheminformatics, DOI 10.1186/s13321-026-01266-7** | 阅读全文的研究目标、15 种 splitting 方法比较、模型选择分析和讨论 | 在 15 个药物发现任务中系统比较 15 种 train-test split，并明确区分**性能估计偏差**与**模型选择质量**；不同 split 可大幅改变性能估计，但不一定明显改变模型选择质量。citeturn708102view0turn679656view2 | **非常重要的概念近邻。** 它直接支持你们 OPPORTUNITY 负案例的意义：分数膨胀不等于选择一定错误。也意味着“我们首次区分 score inflation 与 selection error”不能写。 |
| **Han, Huang & Wang, 2024, “Model Assessment and Selection under Temporal Distribution Shift”, ICML 2024, PMLR 235:17374–17392** | 阅读 PMLR 摘要、方法概要与模型比较设计 | 针对时间分布漂移研究模型性能估计和候选模型选择，提出 adaptive rolling-window estimator 和 pairwise tournament。citeturn886276view2 | 对“在分布变化下比较候选并选择模型”构成先例，但没有多模态共享上下文、预处理语义或录制级来源问题。 |
| **Varga, 2024, “Mitigating Data Leakage in a WiFi CSI Benchmark for Human Action Recognition”, Sensors 24(24):8201, DOI 10.3390/s24248201** | 阅读全文的问题、数据划分修正和重新训练结果 | 识别 WiFi CSI HAR benchmark 中训练/测试 subject overlap，重新设计无泄漏划分并重训多种模型，发现修正后性能显著下降。citeturn886276view4 | 直接说明 **2024 年 HAR 社区已经高度关注来源分组与泄漏**。你们不能把“来源相关划分”本身当创新；必须突出预处理候选的**差异收益**和选择后果。 |
| **Rehman, Ali, Khan & Okpala, 2024, “Human Activity Recognition: A Comparative Study of Validation Methods and Impact of Feature Extraction in Wearable Sensors”, Algorithms 17(12):556, DOI 10.3390/a17120556** | 阅读摘要、验证设置和主要结果 | 比较 wearable HAR 中不同 validation 方式和 feature extraction，报告 k-fold 与 LOSO 等协议下明显不同的性能。citeturn410235search8 | 对“验证协议影响 HAR 分数”构成近期直接先例；不涉及同一伴随模态对两个预处理候选差异增益，也没有外层 preprocessing regret。 |
| **Preprocessing Strategies for Animal Behavior Classification Using Inertial Sensors, 2026, Sensors 26(17):5353, DOI 10.3390/s26175353** | 阅读官方摘要和主要实验结论 | 在多套惯性动物行为数据上系统比较 filtering、normalization 和 representation；不同算法对预处理的敏感性明显不同，z-score 往往较好而 high-pass 平均表现较差。citeturn562219search0 | 直接提醒：**预处理收益依赖学习器**已经是近期实证事实。你们 8 树、128 树、RBF 的差异不能包装成意外的新机制，而应作为边界条件。 [官方全文](https://www.mdpi.com/1424-8220/26/17/5353) |
| **Hessel & Lee, 2020, “Does my multimodal model learn cross-modal interactions? It’s harder to tell than you might think!”, EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.62** | 阅读 ACL 官方摘要、方法/主要贡献说明 | 提出 EMAP，将模型预测投影到不包含跨模态交互的函数空间；在多个 image-text 分类任务中说明性能提升本身不能证明模型真正利用了跨模态交互。citeturn192300search0 | 是创新一必须引用的基础先例。它直接约束你们的表述：**macro-F1 的增益差不是模型内部非加性交互的证明。** [ACL官方PDF](https://aclanthology.org/2020.emnlp-main.62.pdf) |
| **Wang, Tran & Feiszli, 2020, “What Makes Training Multi-Modal Classification Networks Hard?”, CVPR 2020** | 阅读 CVF 官方论文的摘要、主要实验和方法结论 | 发现多模态训练可能不如最佳单模态；不同模态过拟合、泛化速度不同，并提出 Gradient-Blending。citeturn192300search2 | 说明“多模态不同来源对训练产生非对称影响”不是新现象。你们的新意需要落在**预处理比较被伴随模态重新排序**，而不是一般 multimodal imbalance。 [CVF官方PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf) |
| **Dehghani, Sarbishei, Glatard & Shihab, 2019, “A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors”, Sensors 19(22):5026, DOI 10.3390/s19225026** | 阅读全文的协议比较、结果和讨论 | 比较 overlapping 与 non-overlapping windows，在 subject-dependent 与 subject-independent validation 下显示窗口方案的收益会随验证方式改变。citeturn192300search1 | 是创新三最早必须正面承认的 HAR 近邻之一。“一种处理在一种验证下更好、换验证后优势变化”已有先例。你们的增量是**完整候选排序和外层选择代价**。 [官方全文](https://www.mdpi.com/1424-8220/19/22/5026) |
| **Moscovich & Rosset, 2022, “On the Cross-Validation Bias due to Unsupervised Preprocessing”, Journal of the Royal Statistical Society Series B, DOI 10.1111/rssb.12537** | 阅读论文的理论问题、主要结果与模型选择讨论 | 理论分析在 cross-validation 外先做 data-dependent unsupervised preprocessing 会产生 CV 偏差，而且偏差方向取决于数据、转换和学习器；讨论了对模型选择的影响。citeturn700515search0turn700515search7 | **直接阻止将“预处理×验证协议交互”宣称为新发现。** 你们的价值是不同：共享录制上下文并非单纯无监督预处理泄漏，而且你们能通过逐路真实信号替换定位来源，并测外层选择后果。 |
| **Napoli et al., 2024, “A benchmark for domain adaptation and generalization in smartphone-based human activity recognition”, Scientific Data 11:1192, DOI 10.1038/s41597-024-03951-4** | 阅读数据集/benchmark 的处理定义、跨库统一与用途 | DAGHAR 系统处理多个手机 HAR 数据集的单位、采样、重力、标签等异质性，用于 domain adaptation/generalization benchmark。 | 它说明**HAR 数据统一处理本身已经是明确研究主题**。因此你们不能把“不同库单位不同、需要 harmonization”作为核心创新；你们更独特的是**评价流程有时会反向奖励没有统一的处理**。 |

另一个值得注意的跨领域背景是 2024 年的 MRI harmonization 多中心研究：它专门展示若在全数据上估计 harmonization 参数会造成 leakage，并强调 harmonization 必须置于正确的训练流程中。这个方向进一步说明，“物理/统计 harmonization 是否有益”与“评估流程是否正确”本身已是成熟方法学问题。citeturn562219search8

Nature Methods 2024 的数据泄漏实践指南以及 Nature Communications 2024 的 connectome leakage 实证同样把**相关个体、预处理、特征选择与测试信息进入训练**列为需要显式审计的来源。它们不是你们的直接近邻，却说明审稿人会用非常严格的数据生命周期视角检查这篇稿件。citeturn562219search1turn562219search2

---

## 三项创新逐项审稿裁决

### 创新一：逐路替换伴随信号并比较两个预处理候选的增益

### 裁决：成立，但必须从“新的模态贡献方法”降级为“新的预处理评价诊断设计”

最强反驳是非常明确的：

> **审稿人会说：modality occlusion、permutation、ablation、input replacement、EMAP 都已经有人做了。你这里只是把两个 F1 差再做一次差，数学上并不新。**

这个反驳基本成立。Hessel & Lee 已经说明不能用任务性能直接推断跨模态交互；Gapp 等人已经明确提出用模态遮挡定量测 contribution；2026 年 Hamza-Cherif & Settouti 甚至同时做了 leakage-controlled evaluation、modality-specific analysis 和 comparative conclusions。citeturn192300search0turn940169search1turn940169search2

**但你们仍然有可以守住的增量。**

现有工作大多问：

> “这个模态对这个模型有多少贡献？”

你们问的是：

> “同一个真实伴随模态，是否给**两个竞争性预处理方案**提供了不同程度的评价增益，从而改变研究者对 preprocessing 的相对判断？”

诊断对象变了。

而且你们的替换不是把音频置零或换随机噪声，而是在**同一次真实录制内部使用真实音频块**，并保持目标动作窗、标签和各自已经拟合好的模型不变。这比普通 mask 更接近一个有物理意义的 counterfactual-like diagnostic，但因为两种音频状态并非随机分配、模型训练过程和录制结构复杂，仍应叫**配对替换/对照**，不要称因果干预。

### 可以直接写入论文的贡献措辞

中文：

> **我们提出一种面向竞争性预处理方案的配对伴随信号审计。该审计固定目标窗口、标签及各方案各自已拟合的模型，以同一录制中的真实伴随信号块进行替换，分别测量每个预处理方案获得的性能增益及其增益差，从而判断共享上下文是否改变预处理方案的相对评价。**

英文：

> **We introduce a paired context-substitution audit for competing preprocessing pipelines. Holding target windows, labels, and each pipeline-specific fitted model fixed, we replace a real co-recorded context block and measure the performance gain for each preprocessing alternative and the difference between these gains, thereby identifying when shared context changes the relative evaluation of preprocessing choices.**

这段话可以成立。

### 不能写的主张

不能写：

- “首次提出多模态输入替换/模态贡献分析”；
- “证明音频与单位处理存在非线性交互”；
- “6.94 个百分点是音频的因果效应”；
- “共享音频就是数据泄漏”；
- “只要整行没有重复，传统去重就无法处理这类问题”——你们只证明了这一具体流程；
- “排名翻转是普遍现象”。

特别是 **difference-in-differences 式的宏 F1 增益差不等于模型内部 cross-modal interaction**。Hessel & Lee 的工作正是这一表述的主要理论警告。citeturn192300search0

### 最少必要补实验

我认为还差一个真正能让核心解释“输掉”的实验：

**冻结一个新的自然多模态数据流程，在看最终分数之前预先规定：**

- 两个 preprocessing candidates；
- 哪一路伴随信号可替换；
- familiar / matched-unfamiliar context 的定义；
- 学习器；
- 主指标；
- 判定“差异收益存在”的阈值/统计方法。

关键不要求再次出现 ranking reversal。真正要验证的是：

\[
\Delta_A =
S(A,\text{familiar})-S(A,\text{unfamiliar})
\]

与

\[
\Delta_B =
S(B,\text{familiar})-S(B,\text{unfamiliar})
\]

是否稳定存在有意义的差：

\[
\Delta_A-\Delta_B.
\]

**如果新数据上两者基本相等，论文仍可作为 ExtraSensory 的深入 case study，但应停止把配对审计包装成普遍有必要的方法。**

另外一个成本很低、很有价值的对照是：

> 对同一测试动作，比较“训练确实见过的音频块”与“同人/同标签/同录制条件匹配、但训练没见过的真实音频块”。

这样可以进一步区分：

- exact exposure / 记忆效应；
- 同录制声学环境；
- 一般有信息的音频上下文。

当前实验已经接近这个问题，但如果能把背景、训练窗口数量和物理块身份完全冻结，会使机制解释明显更干净。

---

### 创新二：测试输入不变的平台作为训练端负对照

### 裁决：作为独立创新只“部分成立”；作为创新一的机制证据非常强

我不建议把它写成论文第二项主创新。

最强反驳是：

> **只改训练数据，保持某个测试组输入不变，看该组预测是否变化，这本质上就是训练端干预/negative control/domain shift 分析。为什么是新方法？**

这个反驳成立。

跨站点 harmonization、group-specific preprocessing、training-data attribution、negative controls 都早已使用类似逻辑。MRI harmonization 研究也已经强调：训练阶段如何学习/应用 harmonization 参数会决定未见站点表现。citeturn562219search3turn562219search8

**真正值得保留的是这个设计对你们自己的解释具有很强排除力。**

iPhone 子组做到：

- 两套 pipeline 的测试加速度没有任何数值差异；
- 伴随音频条件相同；
- 改变的是 Android 训练数据；
- iPhone 预测仍发生大量变化，并且方向随着音频熟悉性变化。citeturn790126view0

因此至少可以排除“iPhone 自己被换算后变得更好/更差”这一解释。

这应该被写成：

> **an unchanged-test-input negative control**

而不是“新算法”。

### 可守住的贡献措辞

中文：

> **为区分测试端数值变化与训练分布变化，我们进一步利用一个测试输入在两种处理下完全一致的平台作为负对照。该设计表明，选择性修改另一平台的训练尺度即可改变未修改平台上的预测及其预处理排名，因此整体结果不能解释为各平台独立从自身单位换算中获益。**

英文：

> **To separate test-side transformation effects from training-distribution effects, we exploit a platform whose test inputs are identical under both preprocessing alternatives as an unchanged-input negative control. The analysis shows that selectively rescaling another platform in the training set can alter predictions on the untouched platform, ruling out a purely test-side explanation.**

### 不能写

不能写：

- “证明 Android 换算因果地伤害/帮助 iPhone”；
- “证明模型学习了平台身份”；
- “证明跨平台 spillover 是新的机器学习现象”；
- “这是独立于创新一的第二种新方法”。

**最好的处理是把创新二吸收到创新一下面，作为其最强的机制验证。**

MotionSense 则作为受控迁移，SHL 作为负边界：

- MotionSense：差异收益可在另一采集条件中人为重现。citeturn286593view0
- SHL：即便 Wi-Fi 对任务极有用，换一次日志来源可能根本不改变实际输入和预测。citeturn790126view1

这样反而形成非常成熟的故事：

> **来源标识改变 ≠ 输入改变；输入改变 ≠ 相对评价改变；相对评价改变 ≠ 一定排名翻转。**

这是目前论文非常值得保留的认识。

---

### 创新三：完整留出新录制，测量验证协议导致的选错处理

### 裁决：作为“新的 CV 方法”不成立；作为“选择后果审计”成立

这里最危险的写法是：

> “我们发现随机/同录制验证会高估性能，所以提出录制级验证。”

这基本没有新颖性。

Dehghani 2019 已经展示 HAR 中处理收益依赖验证方式；Moscovich & Rosset 对预处理导致 CV bias 做了理论分析；Varga 2024 和 Rehman 2024 又分别在无线 HAR、wearable HAR 中实证强调了 group-level split 与 validation 方法。citeturn192300search1turn700515search0turn886276view4turn410235search8

2026 年 Crucitti & Mosquera Orgueira 更进一步，明确把：

- performance estimation；
- model selection quality

分开研究，并发现 split 对前者的影响可以很大，但未必显著破坏后者。citeturn708102view0turn679656view2

**这恰好说明你们 OPPORTUNITY 的负案例不是“失败”，而是非常好的论文证据。**

### 你们真正可以守住的增量

你们不是只问：

> “同录制验证分数是不是更高？”

而是按三层递进：

1. **不同 validation arrangement 给每个 preprocessing candidate 增加多少分？**
2. **这些增益差是否改变候选排名？**
3. **如果真的按这个排名选方法，在完整新录制上付出多少 regret？**

ExtraSensory 给出正例：

- 同录制验证导致错误选择；
- 外层完整录制上付出约 2.12 点；
- 但几乎全部收益都可以由固定 g 获得，因此不能夸大 adaptive selector。citeturn261218view4

你提供的 OPPORTUNITY 设计则是负例：

- 同场验证把绝对分数抬高；
- 但两个验证协议仍选择同一 preprocessing；
- 外层预测相同。

如果正式复现实验包确认这些数字，它正好说明：

> **absolute optimism 并不必然变成 selection regret。**

这比再找第三个排名翻转数据集更有科学价值。

### 可写入论文的措辞

中文：

> **我们进一步将验证偏差从“分数是否膨胀”推进到“是否实际改变处理选择”。在录制级外层测试中，我们比较验证协议产生的预处理排序与真实新录制表现，并同时报告一个发生选择错误的案例和一个虽有显著分数抬升但未改变选择的案例。结果表明，评价偏差是否具有决策后果取决于不同候选获得的相对增益，而非验证分数的绝对抬升。**

英文：

> **We move beyond measuring validation optimism to testing whether it changes preprocessing decisions. Using complete recordings excluded from both fitting and selection, we compare validation-induced preprocessing rankings with their realized performance on new recordings, including both a case where validation changes the selected preprocessing and a case where substantial score inflation leaves the selection unchanged. The results show that decision consequences depend on differential gains between candidates rather than on absolute validation inflation alone.**

这个表述我认为是成立的，而且比“我们提出 nested CV”强得多。

### 不能写

不能写：

- “首次提出录制级 nested cross-validation”；
- “同录制验证一定会选错预处理”；
- “另录制验证能自动找到最优方案”；
- “我们的选择器显著优于固定 g”；
- “这些结果证明对未见用户也泛化”。

当前外层是**已知人员的新录制**，不是 unseen-subject generalization。

### 最少必要补实验

这一部分比创新一更接近完成。

真正需要的是把 selection regret 预先定义清楚，例如：

\[
R =
S_{\text{oracle outer best}}
-
S_{\text{validation-selected}}
\]

并同时报告：

- 同录制验证的 regret；
- 另录制验证的 regret；
- 固定 g；
- 固定 RMS；
- oracle 上界。

统计单位应优先围绕人/录制，而不是把数千窗口当独立样本。

如果 OPPORTUNITY 的预注册负案例可以在公开复现实验包中重新生成，**我认为没有必要为了“补正例”再追第三个翻转数据集。**

停止条件也应明确：

> 如果在后续预先固定的数据中，另录制选择始终只与简单固定物理规则持平，则停止宣传“自动 preprocessing selection”，把贡献严格定位为**evaluation audit**。

这是完全可以发表的结论，并不意味着研究失败。

---

## 建议补实验、停止继续堆结果的界线

现在最不值得做的是继续在同一批 ExtraSensory 窗口上增加十种分类器。已有 8 树、128 树、两种 RBF 已足够说明**学习器依赖性**，而近期惯性预处理研究本来也明确表明 normalization/filtering 的收益随算法变化。citeturn562219search0

下一轮只建议做三类实验：

| 优先级 | 实验 | 真正要排除什么 | 什么结果都应该接受 |
|---|---|---|---|
| **最高** | 冻结一个新的自然多模态流程，预注册两种 preprocessing、伴随模态替换、主指标 | 创新一是否仅是 ExtraSensory 特例 | 即使没有排名翻转也保留；关键看 differential gain 是否存在 |
| **高** | exact-seen context vs matched-but-unseen context | 当前效应究竟来自具体块暴露、同录制背景，还是一般语义信息 | 效应消失就缩窄“记忆”机制，不改结果 |
| **高** | 公开重生成 OPPORTUNITY 外层结果，并统一输出 regret 表 | 给创新三一个真正冻结、负向的外层对照 | 即使两验证完全相同也成立，因为这就是重要负例 |

如果有资源做第四项，我会优先做**自然的 unchanged-test-input negative control**，而不是增加模型：

> 找一个新数据源，其中 preprocessing 只改变一个训练 group，而另一个测试 group 的输入天然完全不变；在评分前规定比较。

如果做不到，iPhone 结果就保留为**事后机制诊断**，不要提升为独立贡献即可。

我不建议继续投入：

- 更多 tree 数量；
- 更多随机种子；
- 为了寻找翻转而遍历很多数据集；
- 新的深度网络；
- attention；
- 把 SHL 也强行制造成排名翻转。

SHL 当前最有价值的地方恰恰是它告诉你：**伴随信号很有预测价值，不代表“换一次来源记录”就改变实际模型输入，更不代表 preprocessing 排名一定变化。** citeturn790126view1turn790126view2

---

## 论文最终应怎样重构

### 建议只保留两项主创新

**贡献一：Paired Context Audit of Competing Preprocessing Pipelines**

包含：

- hidden recording provenance 发现；
- 逐路真实伴随信号替换；
- 两个 preprocessing 的分别增益与增益差；
- iPhone unchanged-input negative control；
- MotionSense 受控迁移；
- SHL 的输入不变负边界。

这里的主问题是：

> **共享上下文是否公平地帮助所有 preprocessing candidates？**

不是“音频是否有用”。

**贡献二：From Differential Gains to Selection Consequences**

包含：

- 同录制 vs 另录制 validation；
- preprocessing ranking；
- 完整新录制 outer evaluation；
- fixed-g baseline；
- ExtraSensory 错选正例；
- OPPORTUNITY “分数虚高但没有错选”的负例。

这里的主问题是：

> **评价偏差何时真的会改变研究者的处理决策？**

这样的两项贡献比现在拆成三项更强。

### 单位部分应扮演什么角色？

单位是**物理语义锚点和现实案例**。

它提供了一项很多 multimodal benchmark 没有的优势：

> 哪个单位表示物理上正确，可以依据发布约定或独立测量确定，而不是看哪个分类器分数高。

因此你们可以清楚展示：

**physical correctness ≠ classifier preference**。

这一点值得写，但必须注意：

- g 和 m/s² 都是合法单位；
- “发布尺度不同”不等于数据错误；
- 只有当下游 pipeline 要求统一语义而单位信息丢失时，才产生 harmonization 问题；
- 分类表现不能反推物理单位真值。citeturn790126view2

### 论文定位

我不建议把论文定位成：

> “一个新的单位自动识别算法”。

也不建议定位成：

> “一种新的通用多模态解释算法”。

更准确的是：

> **一篇多模态感知 / HAR 评价方法学与实证审计论文。**

一个较合适的题目是：

> **When Shared Context Changes Preprocessing Rankings: Paired Modality Audits and Recording-Held-Out Selection in Multimodal Activity Recognition**

或者更保守：

> **Auditing Preprocessing Comparisons under Shared Multimodal Context in Human Activity Recognition**

这个故事比“单位错误→陀螺核验→分类”更有辨识度，因为近年关于 HAR harmonization、validation leakage、多模态贡献的文献已经很多；你们真正少见的组合是：

> **共享伴随信号对竞争性 preprocessing 候选的收益不对称 → 相对排名变化 → 新录制选择后果。**

### 从工作量、创新和故事三个维度评分

我的审稿式判断：

| 维度 | 当前评价 |
|---|---|
| **工作量** | **足够。** 已经不是工作量不足，而是实验过多，需要删枝 |
| **实验严谨性** | **中上。** 有真实替换、unchanged-input 对照、独立采集、负结果和外层录制；但一部分机制分析明显是看过结果后的 post-hoc |
| **方法新颖性** | **中等。** 单个技术组件均有先例；组合到“竞争性 preprocessing 的差异收益审计”上具有可辩护增量 |
| **实证新颖性** | **中等偏强。** 尤其是单位有独立物理参照，而 classifier preference 会随共享上下文改变这一链条 |
| **叙事完整性** | **已经可以成稿。** 前提是压缩成两项贡献，不再把每个实验都叫创新 |
| **普适性** | **目前有限。** 核心 ranking reversal 主要还是 ExtraSensory；MotionSense 为受控迁移，SHL 为边界，OPPORTUNITY 为选择负例 |
| **是否需要为了 CCF B 再堆算法** | **不建议。** 先把它写成一篇边界诚实的评价/实证论文，再按最终贡献选刊 |

如果我是审稿人，目前我的意见会是：

> **有明确研究价值，值得修后继续审。最大的新颖性风险不在“别人已经完全做过”，而在作者若把常见的 modality ablation、grouped validation 和 nested selection 分别包装成三项新方法，会显得夸大。若重构为一个针对竞争性 preprocessing 的配对 context audit，加上一个 recording-held-out selection-consequence evaluation，并主动引用最近三年的近邻工作，我会认为贡献边界是清楚且有辨识度的。**

---

## 检索范围、引用质量与局限

本轮重点检索了 **2023-12-03 至 2026-12-03** 的英文同行评审文献，并向前追溯了 Hessel & Lee 2020、Wang et al. 2020、Dehghani et al. 2019、Moscovich & Rosset 2022 等直接方法先例。检索主题覆盖 multimodal modality attribution/occlusion/permutation、leakage-free multimodal evaluation、preprocessing ranking、validation protocol、group/session split、HAR leakage、model selection under shift、harmonization leakage，以及数据来源/provenance。优先采用官方会议、出版社全文和开放 PDF。citeturn940169search1turn940169search2turn940169search3turn886276view4

没有把仅标题相关但方法不近的论文列为“直接威胁”；也没有因为搜索未发现完全相同的方法组合就声称“首次”。Hammerla & Plötz 2015 等部分早期文献在当前检索环境中只取得可靠元数据/摘要而没有完整出版社正文，因此本报告没有依据其不可见的细节提出新的精确主张。

GitHub 方面，本轮能够直接读取固定提交 `233ad1b` 中 ExtraSensory、MotionSense、SHL、selection review、hidden-record audit 和 reassessment 等材料；指定的 `studies/opportunity_rank_20261203/README.md` 当前通过 Web 工具无法读取，因此 OPPORTUNITY 的精确数字没有被冒充为本轮独立复核结果。正式成稿前，**我建议把这一项作为下一步最先修复的可复现性缺口。**

最终判断可以压缩为一句话：

> **创新一可以成立，但创新点不是“模态替换”，而是“用配对真实伴随信号比较竞争性 preprocessing 的差异收益”；创新二不是独立创新，而是非常好的 unchanged-input 机制负对照；创新三的 nested/grouped evaluation 不新，但把差异收益落实为 preprocessing 排名和完整新录制上的 selection regret，并同时展示会错选与不会错选两种情况，是可以守住的评价贡献。**