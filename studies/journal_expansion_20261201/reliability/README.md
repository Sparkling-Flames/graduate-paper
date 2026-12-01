# 比值、绝对激励与复核：实际方法扩展

## 当前结论

**绝对角速度适合用于识别证据不足；仅把它添给普通分类器，没有自动获得跨域可靠性。** 已完成三域留一外测。原A加旧低运动门控，在HAR-PMD主预算上由25错变0错；但此门控受此前已经看过的HAR-PMD错误启发，属于探索性改造，不是新的独立确认。LDA有小幅改善，普通logistic和浅树反而在没有见过的低运动域出现高分错误。适合继续研究“如何识别该不该自动判断”，不支持把一个二维分类器直接当作已解决的算法。

这不是否定迁移和改造方法的创新价值。相反，本轮已把“比值是否丢失可靠性信息”变成了明确的可测问题，并给出真实对照。需要创新的是如何利用已有方法解决传感器上的具体结构，不能把模型分数当作已验证的可靠性。

## 数据与本轮边界

RIDI 52段、OxIOD严格时序版85段、HAR-PMD 1308段，共1445个已有真实录制；每段SI/g两种编码配对。三折中，一整库仅用于评价，其余两库拟合模型；每个训练库等权。模型只看ratio及gyro的对数RMS，不看目标活动、人员、型号或目标单位标签。模型/标准化的全部参数只由训练库获得。目标库只按无标签分数排序，主点自动量仍取13/17。

这些数据此前已经用来探索问题，所以“留一数据集”表示本轮拟合独立，不代表研究者从未看过的确认性试验。RIDI中的person为未完整验证的文件前缀，人员分组仅按可用标识报告。

[评分前协议](protocol.md) · [代码](run.py) · [逐输入特征](results/input_features.csv.gz) · [配对预测与所有排序](results/paired_predictions_and_ranks.csv.gz)

## 主点：相同请求和实际自动量

表格为SI误放大/g漏转换。各域所有方法在主点均能填满名额。

| 方法 | RIDI，自动80 | OxIOD，自动130 | HAR-PMD，自动2000 |
|---|---:|---:|---:|
| 原A逐窗比值 | 0/0 | 2/0 | 0/25 |
| 原B两路中位数 | 0/0 | 5/0 | 0/28 |
| 原C加速度Q75 | 0/0 | 7/0 | 399/6 |
| A + 原低运动硬门控 | 0/0 | 2/0 | 0/0 |
| B + 同一门控 | 0/0 | 5/0 | 1/0 |
| C + 同一门控 | 0/0 | 7/0 | 300/6 |
| 只看ratio的logistic | 0/0 | 0/0 | 0/45 |
| ratio + gyro的logistic | 0/0 | 0/0 | 0/44 |
| ratio + gyro的LDA | 0/0 | 0/0 | 0/21 |
| ratio + gyro的深度3树 | 0/0 | 5/0 | 0/83 |
| 二维logistic + 原低运动门控 | 0/0 | 0/0 | 0/1 |

[主点CSV](results/primary_results.csv) · [50%至100%工作点](results/working_points.csv) · [所有整数预算](results/risk_coverage_all_k.csv.gz)

门控定义完全沿用旧源阈值，低运动直接转复核。在HAR-PMD，其可自动输入最多2244/2616，所以请求90%或100%时不能填满名额；CSV明确保留`unmet_slots`。这些点不称为同自动预算比较。RIDI和OxIOD没有达到这个旧低运动门槛的录制，因此门控不会改变其原A结果。

## 高分错误揭示的联系

在HAR-PMD留出折，训练端只有RIDI和OxIOD的137个录制，没有HAR-PMD的极低角速度场景。二维logistic对gyro的标准化系数仅约−0.018，几乎仍由ratio决定；添加绝对强度并未让训练数据凭空提供未见过的可靠性规则。

主点中：二维logistic的44错有43个属于低运动；LDA的21错有20个属于低运动；浅树的83错有69个属于低运动。模型高分也不能解决这个问题：LDA分数至少0.99的2601份输入仍有41份g漏转换，浅树此分数区间的2358份输入有106个g错误。此处分数是模型内部输出，未作跨域概率校准。

训练RIDI+OxIOD时，整批gyro中位RMS范围为0.1756–1.1364 rad/s。LDA的21个主点错误、二维logistic的44个主点错误全部低于训练最小值。这个区间比较是评分后机制诊断，不用于改变本轮排序。[训练支持范围核查](results/gyro_support_audit.csv)

按HAR-PMD参与者对比原A：A加门控使20人少错、91人持平、无人增错；LDA使14人少错、85人持平、12人增错，仅净少4次。不能用LDA总体21对25就声称普遍改善。

[高分错误与门控前后](results/high_confidence_errors.csv) · [错误输入](results/error_cases.csv.gz) · [每人配对](results/primary_person_pairs.csv) · [人/型号/活动/低运动分组](results/primary_subgroups.csv) · [已拟合参数](results/fitted_models.json)

## 对研究问题的决定

1. **支持继续的问题：** 单位选择和“证据是否足够自动选择”需要不同信息；ratio适合尺度区分，但低角速度下必须考虑绝对激励与分布支持。
2. **尚不成立的主张：** 加一个gyro特征或学习一个二维分类器就已经解决低运动；高模型置信分数保证跨域正确；A门控0错是独立复现。
3. **下一项有辨别力的验证：** 在不用于设门控的新低运动采集条件上验证可靠性约束，并与统一去重力处理机制实验相连。若处理差异导致不同设备噪声底，单个固定gyro阈值是否可迁移必须实际检验。

## Source-only补充

`source_only.py`在协议已写定后仅使用DAGHAR UCI训练集拟合相同候选模型。按源参与者×活动重采样32窗，20批/组；源活动标签只帮助构成同任务批次，目标标签不参与。结果保存`source_only_results/`，与三域LODO分开解释。批次重采样不新增独立录制或参与者。

已完成：2420个源训练窗，21人、105个人×活动组，构成2100个重采样批次及4200份SI/g输入。下表同样为SI误放大/g漏转换；三库主点预算不变。

| 仅UCI训练的候选 | RIDI，80份自动 | OxIOD，130份自动 | HAR-PMD，2000份自动 |
|---|---:|---:|---:|
| ratio logistic | 0/0 | 0/0 | 0/40 |
| ratio+gyro logistic | 0/0 | 0/0 | 0/43 |
| ratio+gyro LDA | 0/0 | 0/0 | 0/43 |
| ratio+gyro浅树 | 0/0 | 2/0 | 6/41 |
| 二维logistic+旧低运动门控 | 0/0 | 0/0 | 0/1 |

源重采样批次的gyro中位RMS覆盖0.005996–1.028504 rad/s，已经包括较安静的源活动。即便如此，HAR-PMD中二维logistic/LDA的43个主点错误仍有42个低于源训练最小值。原A的25个主点错误也全部低于这个值。训练覆盖差异并未因为增加训练重采样批次而消失；2100个批次不意味着见过2100个独立的新运动条件。

[Source-only主点](source_only_results/primary_results.csv) · [全部预测和排序](source_only_results/paired_predictions_and_ranks.csv.gz) · [训练源行号](source_only_results/training_batches.csv.gz) · [源支持范围诊断](source_only_results/gyro_support_audit.csv)

## 单位决定与复核排序的交叉分解

评分后增加的2×2分析，只交换原A和既有学习模型的决定／排序，没有重新训练。对三个线性模型，在HAR-PMD和OxIOD的主点，仅把**排序**替换成模型排序，就完全得到该模型的错误数；只换单位决定而保留A的排序，仍分别是25和2。Source-only同样如此。因此目前这些主点的改善与恶化主要由**哪些输入被自动处理**决定，而非新增的单位分类边界。

这给“把单位选择和可自动判定性分开设计”提供了直接证据。它只针对所检查的主点和现有模型，不能外推为所有预算下决定函数均无影响。

[分解脚本](decompose.py) · [LODO四格结果](results/choice_ranking_decomposition.csv) · [Source-only四格结果](source_only_results/choice_ranking_decomposition.csv)

## 复算

```bash
python studies/journal_expansion_20261201/reliability/run.py
python studies/journal_expansion_20261201/reliability/source_only.py
python studies/journal_expansion_20261201/reliability/decompose.py
python studies/journal_expansion_20261201/reliability/decompose.py studies/journal_expansion_20261201/reliability/source_only_results
```

第一条仅需仓库已有CSV；第二条另需官方UCI训练CSV（或完整`data/DAGHAR_standardized_v2.zip`）。`run.py`内验证原A复现三库既有主点，并检查SI/g副本完整配对；未修改旧结果。

也支持从官方ZIP逐成员核验获得的 `data/journal_expansion_source/UCI/train.csv`，优先使用此路径；获取入口和原始校验记录见上一层 `fetch_source.py` 与 `source_provenance.json`。
