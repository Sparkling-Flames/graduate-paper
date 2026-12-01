# 投稿现实性：仅保留三个候选

核对日期：2026-12-02。以下区分官方分级/征稿范围与本次审稿判断；没有可比、可靠的当前接受率，故不报告录用概率，也不把 CCF 类别解释成难易顺序。

## 建议

**按当前规模与证据形态，以 Sensors 的扎实传感方法实证论文为现实基线；如果完成固定策略的独立厨房外验、同预算强基线与可解释的表示选择，Pervasive and Mobile Computing 是值得认真准备的 CCF C 目标。CCF TPCI 的 B 类身份已核对，但暂不作为默认目标。**

研究完成于几天之内不决定论文质量。决定目标的是：论文是否回答一个清楚的问题；是否比较了同样真实标签下的强替代方法；是否把独立数据用于真正外验；相反动作规则能否超出一个数据集上的解释。现有厨房小标签预算增益和 UTD 表示反转足以支持进一步准备，不能单凭这些数字保证 B 类发表。

## 三刊比较

| 期刊 | 分级与官方范围 | 本项目适合的论文形态 | 对竞争的判断及目前差距 |
|---|---|---|---|
| **Sensors** | 未列入所核对的 2026 CCF 国际期刊目录；官方范围明确包含 wearable sensing、signal processing、AI-enabled sensing、sensor datasets，并要求完整实验细节以便复现。 | 有物理依据的轻量反类数据复用方法，配合多库重分析、强简单基线、有限但清晰的独立验证和失败边界。 | **目前最现实。** 这是基于论文形态的判断，不是接受率推算。传感 HAR 增强和少样本识别已有大量同题方法，单纯“翻号后涨点”仍薄；可靠证据与可复用结论可形成有意义的差异。不能称保底录用。 |
| **Pervasive and Mobile Computing (PMC)** | **CCF C**；官方范围明确包括 mobile/wearable systems、activity recognition、context-aware computing、ML/DL 与 performance evaluation。 | 以低成本建立或扩展佩戴式动作识别器为场景，提出可部署的表示/增强选择方式，量化需要多少真实标签，在新采集场景下验证其效用。 | **合理但需要补齐的主目标，不能因 C 类而当“容易刊”。** 专业普适计算读者会追问实际采集条件、对象身份、预切动作边界和新场景是否仍有效。当前“已知家具二分类”需要诚实限定，并证明策略不是对单厨房的后验选择。 |
| **CCF Transactions on Pervasive Computing and Interaction (CCF TPCI)** | **2026 CCF B**；Springer scope 明列 mobile sensing、wearable computing、activity recognition、context modeling、smart home。 | 对逆动作迁移形成统一、简明且经外验的研究结论，方法能解释和处理表示依赖、对象条件差异，标注节省有稳定证据。 | **保留为条件成熟后的可选目标。** 没有官方可比接受率支持“TPCI 比 PMC 容易/更卷”的排序，也不能从较新或国内主办推断好投。当前最大风险是核心变换、自动选择与等变思想均有近邻，新增部分若仅两组案例，不足以作强方法贡献。 |

上述难度判断是本次审稿推断。期刊范围证明选题可以进入该刊讨论，不证明论文达到录用标准。公开文献中，AutoAugHAR、MADA、MODA、Retro-Actions、TR-DRL 已覆盖多个主要构件，详见 [文献审查](README.md)；这使“提出一个增强方法”的竞争较拥挤，而“用很少真实标签决定如何复用逆动作，并以新采集条件验证”的具体问题仍有机会。

## 什么结果会改变选刊决策

1. **只有稳定的多库现象与边界，尚无可靠选择器：** 优先按 Sensors 实证方法论文组织。不要为了期刊级别加一个作用不明的网络。
2. **固定策略在独立厨房有收益，且同预算优于真实模板等强基线：** PMC 可作为认真争取的目标。12 人外验有价值，但两种操作不足以单独证明一般性的动作分类法，应将主张限定在已检验条件。
3. **进一步形成可解释、跨动作或跨对象验证的选择规律，解决一个明确的部署成本问题：** 再考虑 TPCI。能否达到这一状态由实验决定；目前不承诺 B 类。

新厨房分数若不理想，也不自动要求整个方向换掉：先检查是否暴露可解释、可预测的条件限制。若最后只能事后挑成功动作、无法超过固定简单策略，则减少方法贡献主张，而不是继续扩大模型复杂度。

## 官方依据及访问说明

1. **China Computer Federation. 2026.《第七版〈中国计算机学会推荐国际学术会议和期刊目录〉正式发布》.** 2026-03-31 发布，页面注明 2026-04-09 勘误更新。[官方发布页](https://www.ccf.org.cn/Academic_Evaluation/By_category/)；[具体文章链接](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)。本轮通过官方页面的搜索索引核对发布信息；直接访问触发站点防护，不声称已从该网页下载附件。
2. **China Computer Federation. 2026.《中国计算机学会推荐国际学术会议和期刊目录》.** 已核对 [PDF 副本](https://scdm-shu.github.io/ccf/2026-CCF-Ranking.pdf) 的 PDF 第 62 页（TPCI, B）与第 63 页（PMC, C），全文检索未列 Sensors。该链接为目录副本而非 CCF 官网托管；PMC 分级与 [CCF 官方分类页](https://www.ccf.org.cn/Academic_Evaluation/HCIAndPC/) 相互核对，TPCI 分级另由下一条官方英文页面核对。CCF 分类页存在更新滞后，不能用其未显示 TPCI 推断该刊仍未列入。
3. **China Computer Federation / HHME. 2026. “PCC 2026 Call for Papers.”** [官方英文页](https://hhme.ccf.org.cn/ZGTZ_PCC_Eng.html)。明确将 CCF TPCI 标为 B-class。本条仅核对分级，不把已经结束的 2026 会议当作当前投稿入口。
4. **Elsevier. 2026, accessed 2026-12-02. “Pervasive and Mobile Computing: Aims and Scope.”** [出版社官方页](https://shop.elsevier.com/journals/pervasive-and-mobile-computing/1574-1192)。
5. **Springer Nature. 2026, accessed 2026-12-02. “CCF Transactions on Pervasive Computing and Interaction: Aims and Scope.”** [出版社官方页](https://link.springer.com/journal/42486/aims-and-scope)。
6. **MDPI. 2026, accessed 2026-12-02. “Sensors: Aims & Scope.”** [出版社官方页](https://www.mdpi.com/journal/sensors/about)。范围于 2026-10-12 更新，[官方更新公告](https://www.mdpi.com/news/18954)。

未使用影响因子、首次决定速度或发行量推算录用难度；这些量不能替代题目竞争与论文成熟度判断。
