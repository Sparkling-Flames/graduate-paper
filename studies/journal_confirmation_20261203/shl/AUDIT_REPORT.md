# SHL 自然上下文复核与训练通道交叉实验

审查对象：`Sparkling-Flames/graduate-paper`，`codex/inverse-review-20261202`，
基准提交 `0e2588034982ef5a81ad232a0d00b74a02bcce4a`。
本轮独立读取当前源码与协议，重新下载官方验证数据并实际重训。

## 结论

**SHL 目前支持“来源编号、输入差异、识别成绩及预处理排名必须分别审计”，
不支持把它写成第二个已经确认的“自然共享上下文导致 RMS 排名翻转”案例。**
新实验进一步表明：原主表同时改变了训练 GPS 的时间邻近性与 Wi-Fi
的上下文对应关系。这两项有明显交互；仅把原对角线成绩差归因于 Wi-Fi
来源复用是不充分的。控制训练量、标签、目标、快信号和表示维数后，Wi-Fi
通道分配确实能改变识别成绩及 RMS 的相对收益，但本轮所有四格都仍由
发布 SNR 优于 RMS。

当前 README 已明确承认 SHL 不支持普遍翻转，应保留该负结果定位。
新结果应增强其机制边界和混杂控制，不能因某些次要处理差值换号就升级
为已获独立外部验证的普遍机制。

## 核查范围与再现情况

完整读取了 README、`protocol.md`、`matched_protocol.md`、`sources.py`、
`reference_check.py`、`experiment.py`、`matched.py`、`verify.py`。
仓库保存预测的独立 sklearn 复算通过，包括 Hips、radio、六字段、外层与
固定模型替换。Hips 本轮没有重新下载原始 Preview 多 GB 分卷，因此对其
原始输入的结论限于代码审查及保存预测核验；新增原始数据实验只针对 radio。

重新下载官方 Challenge validation ZIP，11,381,456 bytes（10.85 MiB），
并下载固定版本作者 notebook 与填充函数。对 143,958 个标签秒，可溯源
49,449 秒全部与作者函数输出逐项吻合；其中 1,886 秒使用另一秒来源。
加入有效 GPS 条件后保留 38,742 秒。数据文件来源、大小和 SHA256 见
`input_manifest.json`。

本轮环境：Python 3.12.16、NumPy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0。
仓库记录环境为 Python 3.11.7、NumPy 1.26.4、pandas 2.3.1、sklearn 1.2.2。
原 radio 主表含 Wi-Fi 的全部六格逐预测完全再现；无 Wi-Fi 的 RMS 两格
总共只有 4 个 seed×target 预测不同，宏 F1 最大差 0.010405 点。
该差异完整保存在 `baseline_replay.csv`，没有用版本差异掩盖或重写原结果。

## 新实验：固定快信号后，只互换训练 Wi-Fi

评分前协议为 `orthogonal_protocol.md`，其 SHA256 保存在运行记录。
不增加模型、种子、阈值或数据集，不筛选反转。

保留原 264 对更新、528 个目标、771 条背景，每个互补训练臂均为 1,035 行。
两个训练臂八类数量均为 241、262、42、46、82、225、50、87；目标八类数量
为 118、124、4、12、84、130、20、36。训练标签及数量在全部替换中保持不变。

对每一对 A/B，训练 GPS 可以取 A 或 B。再独立指定训练 Wi-Fi 是取本侧
实际向量还是另侧实际向量。测试 GPS、Wi-Fi、标签、背景数据均固定。
原主表只观察了“GPS 本侧 + Wi-Fi 本侧”和“GPS 另侧 + Wi-Fi 另侧”
两条对角线；新增两个交叉格用于分离通道分配的作用。

所有条件使用 8 树 ExtraTrees、原三种表示、种子 1–20。每种 Wi-Fi 表示
分别在两候选训练池及背景的并集拟合统一 one-hot 字典，不读取目标行或目标
标签。单列共 50 个输入列、`sqrt` 特征预算为 7；六列共 324 个输入列、
预算为 18。同一种表示内四格维数完全相同。这是机制诊断的固定维数控制，
并非部署流程中只能访问当前训练臂的严格词表拟合，故其对角线数值可与原表
略有差异。不能将单列与六列的效应差简单解释成信息量的独立因果作用。

下表“本侧/另侧”始终依照原高强度 BSSID 前缀 donor 分组。
六字段的实验名称应是“按原高强度前缀配对后替换六列向量”；它没有证明
六列拥有同一个共同来源，详见后面的逐字段审计。

| Wi-Fi 表示 | GPS 训练锚点 | Wi-Fi 向量分配 | 发布 SNR 宏 F1 | RMS 宏 F1 | RMS−发布（百分点） |
|---|---|---|---:|---:|---:|
| 单列 | 本侧 | 本侧 | 94.4484 | 91.6782 | −2.7703 |
| 单列 | 本侧 | 另侧 | 85.8900 | 83.3659 | −2.5241 |
| 单列 | 另侧 | 本侧 | 84.3840 | 82.6154 | −1.7686 |
| 单列 | 另侧 | 另侧 | 83.4347 | 80.6011 | −2.8336 |
| 六列 | 本侧 | 本侧 | 94.1866 | 91.0746 | −3.1120 |
| 六列 | 本侧 | 另侧 | 87.3833 | 85.1999 | −2.1834 |
| 六列 | 另侧 | 本侧 | 86.2524 | 85.3634 | −0.8891 |
| 六列 | 另侧 | 另侧 | 85.8116 | 82.7444 | −3.0672 |

固定 GPS 训练数据，单独将训练 Wi-Fi 从另侧改为本侧，对发布 SNR 的收益
在 GPS 本侧时为 +8.5584 点（单列）或 +6.8034 点（六列）；GPS 另侧时则
仅为 +0.9493 或 +0.4408 点。这显示非加性的描述性交互：不是可以把原总差
无条件分摊给某一路的加性结构。

相应的 RMS 相对收益变化为 −0.2462 / +1.0650 点（单列）与
−0.9287 / +2.1782 点（六列）；但四格主排名均未翻转。
逐次仅从计分中移除五个日期中的一天、保留原模型后，各四格的 RMS 收益
仍全部为负。该检查不等于按日重新训练或独立群体推断。

次要的线性功率表示相对发布 SNR 在个别格仍有正负变化，完整保存在
`rank_effects.csv`。它不是预先指定的 RMS 主比较，也不构成新增部署收益证明。

该干预会构造同日同类但原本不同时间的 GPS/Wi-Fi 组合，改变两通道的
联合对应关系。因此估计的是**训练通道分配和上下文对应效应**，不能进一步
把全部差异命名为纯来源复用泄漏。它的用途是排除原对角线的单因解释。

## 原主表的重要时间混杂

同侧 GPS 训练锚点距目标的中位数为 **1 秒**，另侧锚点为 **1,723.5 秒**；
后者均值 5,197.65 秒，最大 28,441 秒。两臂的训练量与类比例确实相同，
但时间邻近性和快信号构成没有保持相同。

原 radio 不含 Wi-Fi 时，发布表示在两条件的宏 F1 已经是 62.3280% 与
29.2283%，相差 33.10 点；含 Wi-Fi 的 94.7701% 与 82.7540% 差 12.02 点
不宜直接解释为同次 Wi-Fi 更新的专有效应。新交叉实验说明 Wi-Fi 分配仍
有作用，但作用大小取决于快信号锚点。

原配对中，直接用另侧锚点代替本侧时，单列训练 Wi-Fi 有 322/528 个向量
发生实际变化，六列为 368/528。它与“在整个训练表任意一行找到同值”是
两个不同分母的问题，不能用全表同值率替代每对干预的输入变化率。

## 不同日志时间不保证一次新的测量

在原等距 530 个目标中，异源邻秒与目标的高前缀列 528/530 相同、作者
六列 527/530 相同。新读取原始 Wi-Fi 进一步发现，**525/530 的全部 AP
五字段载荷按原顺序就完全一致**，包括完整 BSSID、SSID、RSSI、频率和能力。
按排序多重集或集合比较也为 525/530，原始行没有重复的相同 AP 五元组。
该计数排除了“只是前缀压缩把丰富原始变化抹平”作为这批等距对照的主要解释。

这里比较的是 AP 载荷，忽略 epoch 与官方表中标为 Ignore 的第 2、3 列；
不将行号、计时字段当作信号。不同 epoch 足以定义不同日志更新，不能从
公开日志断言它们是独立无线扫描。现有记录也不能确证具体缓存机制。
因此当前等距替换的强负结果是**干预几乎没有改变模型收到的信息**，不能
推导为“Wi-Fi 来源复用在所有时间尺度上都无效”。

Hips 的单列/六列同值和固定模型预测不变结论已通过保存档核验；上述
525/530 的原始 AP 结论仅属于 radio，本轮没有为 Hips 做原始载荷重建。

## 六字段的来源并不统一

作者为六列分别填充。原 `donor` 仅追踪高强度前缀，不能无条件推广为
整个六列向量的共同来源。

重新给六列各自添加来源秒，再经作者的相同 `ffill/bfill`，能够逐项重建
38,742×6 = **232,452** 个已发布值。主配对中，虽然高前缀 donor 全部
相同，目标与本侧锚点仍有 19/528 的六列向量不同、23/528 至少一个字段
来源秒不同。不同值全部出现在低强度列：SSID_low 19、Capabilities_low 18、
BSSID_low 19；三列高强度值均无差异。

这不是实现错误，而是按单列来源给六列分组时必须保留的限定。

## 前向保持、缺失和时间支持

作者代码先前填、再后填，各限制 **30 行**。它不是纯前向保持，也不是
普遍意义上严格的 30 秒因果窗口。仓库对主高前缀额外施加同日、绝对时差
≤30 秒和两种 outer merge 顺序来源一致的约束。

在 radio 38,742 可用秒中，高前缀有 345 秒来自未来；原主表目标中为
7/528，锚点为 5/528，背景为 0/771。Hips 保存支持表对应 2/352 个目标
来自未来。因此本实验应称为离线已发表填充流程审计，不能直接声称在线
因果前向保持的验证。

六字段审计中，528 个目标有 8 个至少一列来自未来；目标的已知字段均
没有绝对来源年龄超过 30 秒或跨日。只有 415/528 同时满足六列完整、来源
在过去且不超过 30 秒；余者主要涉及低强度字段缺失。完整 38,742 秒中
低强度各列另有一例年龄 31 秒，直接说明按行填充和按秒约束不是同一规则。
因此“未识别的新扫描”“缺失类别”“字段填充年龄”和“同值上下文”应分开。

## 适用边界与稿件建议

1. 样本是满足 Wi-Fi 可追溯、GPS 有效、来源标签纯净、同日同类可配对的
   条件子集。数据质量和类别纯净筛选改变了覆盖范围，不代表完整挑战分布。
2. 跑步只有 4 个 radio 目标，骑车 12 个；宏 F1 对少数类极敏感。20 个树
   随机种子共享这些观测，不能作为 20 个独立实验或参与者。
3. Challenge validation 与 Preview 来自同一 SHL 采集体系；组织者明确
   说明验证资料来自 Preview。Hips/radio 不应写成两次独立采集证据。[2]
4. Hips 原始 SI→g 是全体样本统一线性缩放；radio 的发布 SNR→线性功率→
   线性功率 RMS 则是不同表示。它们都不是 ExtraSensory 跨平台单位错误的
   等价复制。尤其 radio RMS 候选同时改变了对数表示与幅值归一化。
5. 现有等距固定模型替换已提供清楚的边界例。新 2×2 应用于说明原主表的
   快信号时间混杂、通道交互和排名不翻转。若以共享来源普遍导致预处理
   反转为论文主张，现有 SHL 结果仍不足；若以可复算的来源审计及反例为
   方法论证据，现有结果更一致。

## 复现与可入库文件

仅提交新脚本、预先协议、本报告、匿名结果与输入哈希清单。
不提交 `cache/`、原始 Wi-Fi/GPS、作者 notebook、或原研究模块的复制件。
脚本通过 `--repo` 引用仓库现有 `sources.py`、`experiment.py`、
`reference_check.py`，通过 `--cache` 保存私有中间特征。

```bash
python -B fetch_minimal.py --cache /path/to/private-cache
python -B orthogonal.py --repo /path/to/graduate-paper --cache /path/to/private-cache --out /path/to/results
python -B field_sources.py --repo /path/to/graduate-paper --cache /path/to/private-cache --out /path/to/results
python -B raw_payload_check.py --repo /path/to/graduate-paper --cache /path/to/private-cache --out /path/to/results
python -B verify_orthogonal.py --out /path/to/results
```

独立验证使用 sklearn 宏 F1 重算 24 个新格和 12 个基线格，核对配对支持、
训练类比例、训练数量及维数预算。改为可移植 CLI 后实际重跑，所有新预测
数组和 CSV 表与第一次运行完全一致。`verification.json` 保留检查结果。

## 原始文献与代码来源

[1] Dmitrijs Balabka and Denys Shkliarenko. 2021. **Human activity recognition
with AutoML using smartphone radio data.** In *Adjunct Proceedings of the 2021
ACM International Joint Conference on Pervasive and Ubiquitous Computing and
Proceedings of the 2021 ACM International Symposium on Wearable Computers*
(UbiComp/ISWC ’21 Adjunct), pp. 346–352. ACM.
DOI: https://doi.org/10.1145/3460418.3479377.
官方 PDF 入口: https://dl.acm.org/doi/pdf/10.1145/3460418.3479377.
作者代码: https://github.com/dbalabka/shl-activity-recognition-2021/tree/0d2b93c93987a6ccfcc91a6fde26177d8bd07a45.

[2] Lin Wang, Mathias Ciliberto, Hristijan Gjoreski, Paula Lago, Kazuya Murao,
Tsuyoshi Okita, and Daniel Roggen. 2021. **Locomotion and Transportation Mode
Recognition from GPS and Radio Signals: Summary of SHL Challenge 2021.** In
*Adjunct Proceedings of the 2021 ACM International Joint Conference on Pervasive
and Ubiquitous Computing and Proceedings of the 2021 ACM International Symposium
on Wearable Computers* (UbiComp/ISWC ’21 Adjunct), pp. 412–422. ACM.
DOI: https://doi.org/10.1145/3460418.3479373.
大学官方作者稿 PDF:
https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/74437/Wang%20Locomotion%20and%20Transportation%202021%20Accepted.pdf?sequence=2.

本次直接取得并执行的是 [1] 作者公开的固定版本源码，而非竞赛完整模型。
[1] 的 ACM PDF 下载在本环境返回 403，大学 PDF 直接请求返回验证页；没有
把不可访问 PDF 冒充已完整读取。论文题录及 [2] 的数据格式、Preview 关系
另经作者/大学页面与官方稿检索文本核对。这里关于填充细节的主要证据是
已取得的原作者源码和原始官方数据的逐项重放。
