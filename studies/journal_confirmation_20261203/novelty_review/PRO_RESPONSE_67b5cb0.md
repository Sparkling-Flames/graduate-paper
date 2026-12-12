## 核心结论

**你们的创新点存在，期刊线值得继续。最有支撑的贡献，是针对竞争性传感器预处理方案设计了一套来源可追溯的比较诊断，并进一步验证这种评价差异会不会影响新录制上的实际选择。**

这属于**方法迁移、控制设计与实证发现的结合**。已有研究使用过模态替换、模型比较、分组验证，并不能据此否定你们的创新；但你们也不宜把这些通用组件或一个差分公式本身写成首创。

对所给调研报告，我的判断是：**主方向有参考价值，具体评价需要修正。** 主要问题包括：部分近邻文献比报告描述的更直接；部分补实验建议没有充分吸收当前仓库状态；对因果措辞、零结果和创新二能否独立列项的判断过于绝对。

已经整理了两份完整材料：

- 期刊线创新核验与新增发现_20261203.pdf[期刊线创新核验与新增发现_20261203.pdf](sandbox:/workspace/scratch/78c92319f4d5/journal_review_20261203/output/期刊线创新核验与新增发现_20261203.pdf)：16 页，包含逐项判断、文献对应、公式、结果、图表和 18 篇文献的完整题录及实际核验范围。
- 期刊线复算代码与结果_20261203.zip[期刊线复算代码与结果_20261203.zip](sandbox:/workspace/scratch/78c92319f4d5/journal_review_20261203/output/期刊线复算代码与结果_20261203.zip)：本轮复算代码、完整结果及固定版本输入清单。

本次以 `Sparkling-Flames/graduate-paper` 的期刊分支 `codex/journal-confirmation-20261203`、提交 `67b5cb0` 为准。我读取了协议、源码和保存预测，并进行了独立评分与新增诊断；**本轮没有从原始传感信号全量重训。** 分享链接只返回了分享页面外壳，未取得上一轮完整对话，因此接续判断以仓库中的实际状态为依据。

---

## 一、三个创新点分别成立到什么程度

| 创新点 | 判断 | 真正成立的增量 | 当前不能扩大的主张 |
|---|---|---|---|
| **逐路替换伴随信号，比较不同预处理各自获得多少收益** | **成立，是最强主线** | 将模型差异响应思想用于具体预处理比较；结合可核验录制来源、真实伴随块与反平衡安排，使相对评价变化可解释、可复算 | 不能把“比较两个模型”“做模态替换”或差分公式本身宣称为首次 |
| **测试输入不变的平台，用来识别训练端变化的影响** | **成立，值得保留** | 利用 iPhone 输入不变而 Android 训练表示改变的结构，排除测试端自身换算这一解释；揭示训练干预的跨群体影响 | 不能直接推断操作系统因果效应、唯一记忆机制或具体内部决策路径 |
| **在新录制上检验验证协议造成的预处理选择后果** | **成立，属于评价设计的迁移与实证贡献** | 将来源结构问题落实为外层实际选择代价，并与固定物理处理基线比较；同时保留选择不变的案例 | 不能把嵌套验证、外部评估或 regret 概念本身当作新方法；目前也不能证明选择器优于固定统一 g |

**创新二是否单列，是论文组织问题，不是“有没有创新”的客观分界。** 我倾向于将文章组织为两项主贡献，下面容纳三类内容：诊断设计、训练影响与边界、外层选择后果。若采用三条贡献，也完全可以，但应明确每条的贡献类型。

上述判断对应的仓库入口是：[期刊框架](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/imu_next/paper_outline_zh.md)、[固定上下文独立复核](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/fixed_context/REVIEW.md)、[外层选择独立复核](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/selection/REVIEW.md)。

## 二、真正约束新颖性的文献是什么

我没有把“其他领域有人用过类似组件”当成否定依据。需要逐层比较：**研究对象是否相同，控制变量是否相同，测量的量是否相同，最后支持的结论是否相同。**

### 1. ModelDiff 比一般模态贡献研究更接近你们

Shah 等的 **ModelDiff，ICML 2023**，已经研究两套学习算法对同一输入变换的差异响应，使用有意义的特征变换来区分算法。因此，“从单模型模态贡献走向两个模型比较”本身，不能作为主要概念首创。[proceedings.mlr.press](https://proceedings.mlr.press/v202/shah23a/shah23a.pdf?utm_source=chatgpt.com)

你们仍然有明确空间：

- 比较对象是具有物理含义的预处理候选。
- 伴随块的录制来源和训练暴露可以核验。
- 干预使用真实块，并安排块身份反平衡。
- 进一步检验这种差异是否改变新录制上的预处理选择。

**这些具体化工作可以构成方法创新。** 需要把它们写成别人可以重复实施的程序，而不是仅用一个新名称概括现象。

### 2. MM-DETECT 限制了“部分模态共享是首次发现”的说法

Song 等的 **MM-DETECT，EMNLP Findings 2025**，明确研究单模态及跨模态污染，说明部分模态暴露也可能污染评价。[aclanthology.org](https://aclanthology.org/2025.findings-emnlp.556.pdf?utm_source=chatgpt.com)

你们的区别在于：这里能够直接核验来源和暴露安排，并研究**确定的预处理候选之间的比较如何被改变**；MM-DETECT 主要诊断未知训练污染。二者有直接联系，但并未覆盖同一套实验目标。

### 3. “相对分差影响选择”已有直接理论先例

Han、Huang 与 Wang 的 **ICML 2024** 论文直接估计候选损失之差，并将选择的 excess risk 与差值估计误差联系起来。因此，“绝对分数偏多少不一定决定选型，候选间相对差才关键”不能独立宣称为新理论。[arxiv.org](https://arxiv.org/pdf/2402.08672?utm_source=chatgpt.com)

你们可以贡献的是：**这种相对差为什么会失真，如何通过伴随来源和训练暴露结构把它测出来，以及在具体预处理决策上有多大后果。**

这里还要守住一个技术边界：Han 等的理论有自己的损失函数与分布假设，不能直接搬成你们宏 F1 结果的理论保证。

### 4. 外部测试上的选型后果，也已有结构相近的研究

Crucitti 与 Mosquera Orgueira 的 **Journal of Cheminformatics 2026** 研究，在固定外部时间留出上比较不同划分方法，并考察内部选择的模型在外部是否更好。这与创新三具有直接结构重叠。[Springer Nature Link](https://link.springer.com/article/10.1186/s13321-026-01266-7?utm_source=chatgpt.com)

你们的迁移增量是：候选变成物理预处理，伴随来源成为可控制对象，并且有前面的机制诊断支撑。**这是可以成立的迁移贡献，不需要把整个外层评价框架都重新发明。**

---

## 三、原报告哪些地方需要修正

### 1. 不能把所有“预处理 × 验证”研究视为同一问题

Moscovich 与 Rosset 研究的是：**在数据划分之前，利用数据拟合无监督预处理参数，可能造成交叉验证偏差。** 预先确定的物理单位换算，不属于同一种数据依赖拟合机制。因此，该文不能直接否定你们的问题。[arxiv.org](https://arxiv.org/pdf/1901.08974?utm_source=chatgpt.com)

不过，HAR 中确实已有“处理收益随验证方式变化”的直接先例，例如 Dehghani 等关于重叠窗口的研究。因此，你们应把问题限定到**伴随信息来源如何改变竞争性预处理的比较**，而不是泛泛声称“首次发现预处理效果依赖验证”。[mdpi.com](https://www.mdpi.com/1424-8220/19/22/5026?utm_source=chatgpt.com)

### 2. 反平衡已经做了一部分，但更强的背景控制仍未完成

当前代码已经遍历三轮 `rotation` 和三个 `offset`，使同一物理音频块轮流出现在不同测试位置；在每个固定训练条件内，三个测试版本共用同一个模型。

这降低了“恰好某个固定音频块更有信息”的混杂。原报告提出的 matched-unfamiliar 和背景控制，**不能整体当成尚未做，也不能整体当成已解决**：轮换仍会改变背景训练音频和跨模态对应关系。

因此，若只声称“这套受控替换改变了预处理分差”，现有设计有支撑；若要进一步声称“唯一由模型记住某个已见块引起”，还需要独立操纵精确暴露、对应关系与背景材料。[固定音频源码](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/imu_next/fixed_audio_learners_20261203/experiment.py)

### 3. SHL 的证据不只有“替换后输入没变”

当前存在两套不同的 SHL 实验：

- 固定模型的测试替换：大部分替换没有改变实际测量载荷或模型输入。
- GPS × Wi-Fi 的训练交叉实验：预处理分差发生非零移动，但候选排名保持。

后者已经提供了“**分差变化不必导致排名翻转**”的边界证据。把 SHL 只写成一个零结果，会遗漏它的价值。[SHL 审计报告](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/shl/AUDIT_REPORT.md)

### 4. OPPORTUNITY 的访问缺口已经消失

最新提交已有协议、源码、内外层保存预测和结果。我独立复算了内外层评分、选择路由及预测一致性，保存成绩与复算成绩的差异仅为浮点量级。

所以，“先解决 OPPORTUNITY 不可读，再判断”的建议，在当前版本已经过时。[OPPORTUNITY 协议](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/opportunity_rank_20261203/protocol.md)

### 5. 对因果措辞和零结果，应限定范围

在训练行、算法、种子和其他输入固定的计算流程内，可以描述**选择性训练表示干预造成的预测变化**；不能由此推定现实中的操作系统因果效应或唯一内部机制。

同样，一项新数据上的零结果会限制效应的普遍性，但不会自动否定诊断程序。方法的价值也可以体现在：它能区分什么情况下干预没有改变输入、什么情况下分差改变但排名不变、什么情况下最终产生选择代价。

---

## 四、现有结果准确支持什么

### 1. 创新一测到的是“候选分差的移动”

设 \(S_A(z)\)、\(S_B(z)\) 是两个已拟合候选模型在伴随条件 \(z\) 下的评分：

\[
J=
\big[S_A(z_1)-S_A(z_0)\big]
-
\big[S_B(z_1)-S_B(z_0)\big].
\]

它也等于：

\[
J=
\big[S_A(z_1)-S_B(z_1)\big]
-
\big[S_A(z_0)-S_B(z_0)\big].
\]

因此，\(J\) 精确测量**伴随条件改变后，两个预处理候选的评分差移动了多少**。这是一个合适的目标量；公式本身是代数恒等式，新意在实验对象、来源控制与解释。

当前固定音频结果如下，单位均为宏 F1 百分点。负值表示：相较同段未见音频，已见音频使“统一 g 减发布尺度”的相对收益降低。

| 学习器 | 同段直接差分 | 扣除另段位置对照后的差分 |
|---|---:|---:|
| 8 树 ExtraTrees | −6.9363 | −7.0538 |
| 128 树 ExtraTrees | −4.6784 | −4.6134 |
| 全局标准化 RBF | −1.6042 | −1.8012 |
| 按平台标准化 RBF | 0 | 0 |

**6.94 和 7.05 是不同估计量，不应交替使用。** 同样，外层选择的 2.12 点来自另一套队列与实验，不能把它按比例归因为固定音频的 6.94 点。[实验与评分定义](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/imu_next/fixed_audio_learners_20261203/experiment.py)

还需保留一项解释限制：**性能上的差异收益，不等于模型内部非加性交互的直接证据。** 即使两个模型对音频改动的输出变化相同，也可能因为原本距离分类阈值不同而获得不同的准确率收益。Hessel 与 Lee 的研究正是这一解释边界的重要依据。[aclanthology.org](https://aclanthology.org/2020.emnlp-main.62.pdf?utm_source=chatgpt.com)

### 2. 创新二成立，但建议叫“输入不变对照”

当前 820 个 iPhone 测试窗的 119 项树模型输入，在两种单位处理下逐项相同。Android 训练表示被换算后，模型发生变化，iPhone 预测仍可改变。

128 树结果中，统一 g 对 iPhone 的宏 F1 收益为：

- 同段未见音频：约 **+2.01 点**；
- 已见音频：约 **−4.08 点**。

这足以排除“iPhone 自身测试数值被换算”这一解释。但这里并不预期训练改变后输出必须为零，所以 **unchanged-input control，输入不变对照**，比一般意义上的“负对照”更精确。[固定上下文复核](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/fixed_context/REVIEW.md)

### 3. 创新三最关键的限制，是固定 g 基线

我独立复算得到：

| ExtraSensory 外层策略 | 宏 F1 |
|---|---:|
| 同段验证选择：三折均选发布尺度 | 36.1316% |
| 固定统一 g | 38.0635% |
| 另段验证选择：RMS / g / g | 38.2520% |

这里有两个不同结论：

- **另段选择相对同段选择提高 2.1204 点**：支持验证方式会造成实际选择代价。
- **另段选择相对固定 g 只提高 0.1885 点**：不足以证明自动选择优于可靠物理元数据。

已有按人条件区间也区分了这两者：前者约为 **[1.13, 3.01]**，后者约为 **[−0.31, +0.68]**。[外层选择复核](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/selection/REVIEW.md)

关于 **regret**，本轮补上了一个必要核验：穷举三候选在三折上的 \(3^3=27\) 个策略，按拼接外层预测后的宏 F1 评分，RMS/g/g 确实是该有限集合的事后最佳。因此，**2.1204 点在这个明确定义的比较集合内，也等于经验 regret**。不能省略比较集合，更不能把这个看过外层标签的基准当作可部署选择器。

---

## 五、本轮发现了哪些值得写进论文的新内容

### 发现一：可以为零结果给出可推导的预期

按平台标准化的零结果，值得从“没有观察到差异”提升为一个明确的检查基准。

对于满足正齐次关系的特征：

\[
\phi_j(cx)=c^{d_j}\phi_j(x),\qquad c>0,
\]

如果同一平台内训练和测试均采用同一比例换算，并用训练数据逐特征拟合标准化，那么在训练标准差非零时：

\[
\frac{c^{d_j}\phi_j(x)-c^{d_j}\mu_j}
     {c^{d_j}\sigma_j}
=
\frac{\phi_j(x)-\mu_j}{\sigma_j}.
\]

这意味着单位变换可以在模型入口被抵消。相同训练规则和随机实现下，两套候选因而可以给出相同预测。当前按平台标准化实验的 **22,248 对预测全部相同**，与这一预期一致。[固定上下文复核](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/fixed_context/REVIEW.md)

它有严格条件：正比例、组内一致、相同行筛选、有限特征、非退化标准差，以及没有破坏齐次性的裁剪、量化或数值阈值。全局混合标准化没有同样保证，因为这里只有 Android 被换算。

**价值在于为审计建立可预测的零基准，而不是把标准化性质包装成新理论。**

### 发现二：效应不能完全归因于宏 F1 的非线性

我用保存的 128 树预测增加了 accuracy 诊断：

| 条件 | 统一 g 减发布尺度的 accuracy |
|---|---:|
| 已见音频 | −3.2780 点 |
| 同段未见音频 | +0.8778 点 |

直接差分为 **−4.1559 点**；扣除另段位置对照后为 **−4.0831 点**。按人成组重抽的条件 95% 区间为 **[−5.2696, −2.9126]**。

这排除了“现象全部只是宏 F1 非线性聚合造成”的解释。它仍然不能单独证明内部跨模态交互。

这些是本轮保存预测的事后计算，代码和结果已附在复算包中；区间条件于现有拟合预测，不覆盖重训或新采集的不确定性。

### 发现三：排名翻转取决于评价人群构成

我保持模型和所有预测不变，仅改变 Android 与 iPhone 混淆矩阵在评价中的权重，再计算总体宏 F1。

结果是：

- 同段未见音频条件下，统一 g 的总体收益在 **iPhone 窗口权重约 39.96%** 时跨过零。
- 当前 iPhone 窗口权重为 **66.34%**。
- 已见音频条件下，在这条重加权路径上，统一 g 的收益始终为负。

因此，**同一批模型是否呈现总体排名翻转，可以仅因评价权重改变而出现或消失。**

这使论文结论更精确：应报告“在什么评价构成下发生翻转”，并将平台分层结果与总体结果一起展示。39.96% 只是当前固定预测的描述性阈值，没有阈值置信区间，也不是部署规律。

### 发现四：SHL 和 OPPORTUNITY 可以形成有解释力的边界体系

现有证据能够区分几个不同层次：

| 层次 | 当前证据 | 应得到的解释 |
|---|---|---|
| 换了来源标识，实际信息几乎没换 | SHL 530 对替换中，525 对完整 AP 载荷相同，527 对六列模型输入相同 | 来源编号变化不保证干预触达模型输入 |
| 伴随信息有用，但两候选等价 | 按平台标准化结果 | 伴随收益不必形成候选间差异收益 |
| 候选分差移动，排名保持 | SHL 训练交叉实验，分差移动约 −0.93 / +2.18 点 | 差异响应不必越过排名边界 |
| 验证评分改变，选择保持 | OPPORTUNITY 两种验证均选择 RMS，外层预测相同 | 分数变化不必产生选择代价 |
| 选择改变并产生外层代价 | ExtraSensory | 诊断可以揭示具有实际后果的错选 |

其中，SHL 的两套实验估计不同的量，不能合并成一个效应；其 RMS 处理也不是 g/SI 单位换算的重复。[SHL 审计](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/journal_confirmation_20261203/shl/AUDIT_REPORT.md)

OPPORTUNITY 还有一个需限定的地方：两种验证策略的外层预测确实完全相同，但“没有选错”对应既定总体评价层级。20 个“人 × 场次”组合中，有 **5 个**点估计偏向发布尺度；总体五折均选 RMS，不代表每个人每一场都受益。[逐人逐场结果](https://github.com/Sparkling-Flames/graduate-paper/blob/67b5cb07cbeff96f22bf86f3a0432c2376e25ce5/studies/opportunity_rank_20261203/outer_scores.csv)

**这套层次关系，是当前材料中值得进一步提炼的统一认识。** 它使零结果和正结果都能回答具体问题，而不是按“有没有翻转”简单划分实验成败。

---

## 六、我建议期刊线怎样收束

### 主贡献一：来源约束下的竞争性预处理诊断

内容包括：固定目标与各候选模型、真实伴随块替换与反平衡、候选差异收益、输入不变平台对照，以及可推导的标准化零基准。

重点应是：**如何通过可执行的控制设计，判断伴随来源是否改变了预处理比较。**

### 主贡献二：差异收益的选择后果与适用边界

内容包括：新录制外层评价、验证选择与固定物理基线的比较、有限候选事后基准，以及 ExtraSensory、OPPORTUNITY、SHL 和平台构成提供的不同边界。

重点应是：**评价差异何时转化为实际选择代价，何时不会。**

接下来优先完成三件事：

1. **统一估计量与证据对应。** 区分直接差分、扣除对照的差分、策略分差和经验 regret；所有数字指向对应队列、条件和聚合方法。
2. **将现有脚本整理为可复用诊断程序。** 至少记录来源、字段、原始观测、时间支持、实际可用时刻、训练暴露及模型输入是否改变。不要提前宣称通用自动来源恢复器。
3. **只为明确的更强主张追加实验。** 若要主张唯一记忆机制，再做固定背景、独立操纵暴露与对应关系的训练实验；若要主张通用选择器，再做冻结候选与预算、对比固定物理基线的新采集检验。

**当前应加强的是贡献定义、控制解释和程序可复用性。已有证据足以支撑一篇边界明确的方法学与实证稿件，没有必要为了制造更多翻转而持续追加学习器或数据集。**

---

## 主要参考文献

以下是直接影响上述判断的文献；完整 18 篇题录与核验范围见 PDF。

1. **Shah, H., Park, S. M., Ilyas, A., & Madry, A. (2023).** *ModelDiff: A Framework for Comparing Learning Algorithms.* Proceedings of the 40th International Conference on Machine Learning, PMLR, **202**, 30646–30688. [官方 PDF](https://proceedings.mlr.press/v202/shah23a/shah23a.pdf)

2. **Song, D., Lai, S., Wang, M., Chen, S., Sun, L., & Wang, B. (2025).** *Both Text and Images Leaked! A Systematic Analysis of Data Contamination in Multimodal LLM.* Findings of the Association for Computational Linguistics: EMNLP 2025, 10527–10542. DOI: 10.18653/v1/2025.findings-emnlp.556. [官方 PDF](https://aclanthology.org/2025.findings-emnlp.556.pdf)

3. **Han, E., Huang, C., & Wang, K. (2024).** *Model Assessment and Selection under Temporal Distribution Shift.* Proceedings of the 41st International Conference on Machine Learning, PMLR, **235**, 17374–17392. [官方题录](https://proceedings.mlr.press/v235/han24b.html) · [作者公开 PDF](https://arxiv.org/pdf/2402.08672)

4. **Crucitti, D., & Mosquera Orgueira, A. (2026).** *Train-test splits matter more for evaluation than for performance.* Journal of Cheminformatics, **18**, 152. DOI: 10.1186/s13321-026-01266-7. [出版社 PDF](https://link.springer.com/content/pdf/10.1186/s13321-026-01266-7.pdf)

5. **Moscovich, A., & Rosset, S. (2022).** *On the Cross-Validation Bias due to Unsupervised Preprocessing.* Journal of the Royal Statistical Society: Series B, **84**(4), 1474–1502. DOI: 10.1111/rssb.12537. [作者公开 PDF](https://arxiv.org/pdf/1901.08974)

6. **Hessel, J., & Lee, L. (2020).** *Does my multimodal model learn cross-modal interactions? It’s harder to tell than you might think!* Proceedings of EMNLP 2020, 861–877. DOI: 10.18653/v1/2020.emnlp-main.62. [官方 PDF](https://aclanthology.org/2020.emnlp-main.62.pdf)

7. **Dehghani, A., Sarbishei, O., Glatard, T., & Shihab, E. (2019).** *A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors.* Sensors, **19**(22), 5026. DOI: 10.3390/s19225026. [出版社 PDF](https://www.mdpi.com/1424-8220/19/22/5026/pdf)