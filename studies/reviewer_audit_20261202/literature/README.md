# 文献定位与期刊决策复核

核查日期：2026-12-02。审计起点：期刊分支 `a0b7f45daa7b51e890f826b658fbafd2b90312f6`。本文件是对公开文献、数据作者文档与期刊官方范围的核查，不是新的分类实验；下列新 RQ 均为待验证建议。

## 判断

值得继续，但应以**真实传感数据复用链中的单位传播、可核查修复与泛化评估**为主线。单独的 g/SI 分类器、逐窗去均值、随机窗高估识别效果，均不足以承担一篇有竞争力期刊论文的全部创新。最新材料已经足以支撑一个严肃实证研究的核心案例；尚不足以凭实验目录数量判断可以稳投 CCF B，或认为 CCF C 必然容易。

关键区别在于：对真实链条定位的错误或信息丢失，以及这些问题的可复查后果，可以是研究贡献；重新发现文档中早已说明的单位约定，不宜称为新发现。自动单位识别在缺失来源时有用，也不意味着它应替代可查来源与重力参照。

## 最直接的先行工作与应保留的贡献边界

| 既有研究 | 已经解决或明确讨论的部分 | 本项目应怎样定位增量 |
|---|---|---|
| Vaizman、Ellis、Lanckriet（2017）ExtraSensory 原论文及补充材料 [1] | 原论文明确：iPhone 加速度以 g 记录、Android 以 m/s² 记录；作者提取特征前把 Android 换为 g。文中也说明请求的采样率不保证准确，故保存逐样本时间。 | 本项目的价值在逐文件数值核验、追踪后来复用程序是否沿用这一约定、在同一测试行上测量后果。不能把“双平台两种单位”列作未被发现的事实。 |
| Stisen 等（2015）[2] | 系统研究手机/手表设备、传感器与操作系统异质性，并评估 HAR 泛化与缓解方法。 | “跨设备有域差异”不是新问题。应隔离其中可以明确归因于单位语义或处理链的部分。 |
| Hammerla 与 Plötz（2015）[3]；Dehghani 等（2019）[4] | 分段时序的相关性与评估划分会造成乐观估计；对比人员相关与人员独立评估。 | 新案例中的整段音频/纬度被多个子窗共享，是值得展示的具体路径。需要说明它如何遮蔽或反转单位处理的结论，不能只重复“随机窗分数较高”。 |
| Amrani 等（2021；2025）[5,6]；Napoli 等（2024）[7] | 已针对惯性 HAR 数据集做单位、采样频率、重力与标签标准化；2025 年研究整合八个数据集。 | “把单位统一后再训练”本身不是方法创新。可研究来源契约在再发布/特征工程时失效的机制、自动检测的增量与适用边界。 |
| Bradwell 等（2022）[8] | 在另一领域研究单位统一、缺失单位推断及保留原值与换算值。 | 向去重力 IMU 迁移可以成立，但要证明本领域难点和增加的技术内容，例如运动强度/常量分量如何干扰跨模态经验参照。 |
| Xu 等（2023）[9] | 从 IMU 物理过程研究数据增强，并讨论加速度以重力尺度归一化。 | 应避免把“物理启发”作为笼统创新词；逐项说明哪种变换保持了什么、破坏了什么。 |
| Xie 等（2011）[10] | 用输入变换与输出关系测试机器学习程序，表明正常交叉验证成绩不足以替代实现正确性核查。 | 可把蜕变测试迁移到传感器导入与特征单位传播，但须引用来源；领域适配和真实故障检出才是可能的增量。 |

## 对最新叙事的三项修正

1. **不要把既有论文的 97.10% 直接改写成新的低分。** Attoumi 等（2025）[11] 出版社页面确认这一报道及代码仓库；本项目未取得其原始测试行身份，当前是固定子样本、固定代码的配对重放。它能显示同一流程在这些划分下的行为，不能估计原论文准确率应被削减多少。
2. **区分两个机制。** 单位差异造成幅度/特征域变化；同一录制共享的音频与位置造成分组依赖。两者同时存在并不自动构成“单位导致高分”的证据。真正值得做的是交叉设计，量化单位处理效果是否随划分改变。
3. **物理正确与分类最佳不可互相定义。** 单位按数据出处、数值对齐或独立物理参照确定。不能用哪个尺度分类分数更高来反推真实单位。跨平台 macro F1 提高但仍很低，说明修复一个可识别因素，不等于解决整个迁移问题。

## 建议优先验证的 RQ

### RQ1：单位语义修复是否提供超出普通尺度归一化的识别收益？

在同一批录制及人员级划分上比较：原尺度；按可信来源统一；训练集特征标准化；逐窗幅度归一化/单位不变特征；自动核验器；重力参照（确有可用总加速度时）。保持训练与测试行、模型及随机种子配对。用三类结果分开回答：单位正确率、任务表现、原本正确数据被损坏的数量。

这是一项可以结束“新算法”路线的实验：如果简单归一化在下游任务上等效或更好，自动核验仍可能作为质量审计有意义，但不应作为识别精度创新。相反，幅度归一化若损失关键动作强度，且可信单位修复保留该信息，这个差别才值得解释。

### RQ2：单位差异与时间轴差异是否构成可分解的两种平台信息？

采用单位统一 × 实际时间戳重采样的 2×2 设计，并对照随机窗、录制留出、人员留出和跨平台测试。对时间支持采用同一物理片段，避免“纠正采样率”同时改变纳入者。测量平台可预测性、任务指标和处理间交互，不能仅比较四张不对齐的结果表。

理由是 ExtraSensory 原论文已预告采样率不恒定 [1]，当前重放又实测名义 200 点窗在两平台持续时间不同。单位和时长都可能带来平台信号；仅统一一个维度不能完整解释剩余域差异。

### RQ3：能否用单位传播契约在不看活动标签的情况下检出复用链错误？

借鉴蜕变测试 [10]，对已知特征定义写出缩放关系：`phi_j(c*x) = c**k_j * phi_j(x)`。均值、RMS、标准差等通常为 `k=1`；方差和能量为 `k=2`；偏度、峰度、极值位置等通常为 `k=0`，但必须按实际实现逐项确认。还应检验同一物理输入经不同单位声明导入后，规范化表示是否一致。

验证应包含正常链、故意漏转/重复换算、真实再发布或特征链，并报告误报、漏报和未覆盖条件。仅在本项目自己写的函数上通过恒等式检查，不能算完整论文贡献。此工具不能判断未注明来源且已去重力信号的绝对物理单位；其作用是验证已声明转换与实现是否一致。

### RQ4：来源追溯后，还剩下多少波形核验的真实增量？

每条处理链依次增加可用信息：仅表头 → 发布说明/版本 → 导出源码 → 重力旁证 → 六轴波形。分母以真实交付链和物理录制计，报告各层解决多少、仍不确定多少、错改多少。这个问题比扩充同一批数据的合成编码更能决定自动核验器的实用价值。

## 期刊取舍

| 期刊 | 已核实的类别与官方范围 | 对本稿的判断 |
|---|---|---|
| Pervasive and Mobile Computing（PMC） | CCF 2026 C 类 [12]。Elsevier 官方范围明确包含移动/可穿戴系统、活动识别、可信 AI、可靠性与性能评估 [13]。 | 整理后的主要现实候选。应形成跨独立处理链的实证结论和可复用审计产物。不是“CCF C 就容易”；本文目前最可能被质疑的是近邻研究已知性与第二条因果证据链不足。 |
| Sensors | 不在核查的 CCF 2026 目录中 [12]。官方接受传感信号处理、数据集、系统与详尽可复现的实验研究 [14]。 | 不强求 CCF 时的实证路线候选，适合把贡献限定为处理故障、边界和复算材料。不要因其公布较短首次决定时间就推断容易接收。 |
| CCF Transactions on Pervasive Computing and Interaction（TPCI） | CCF 2026 B 类；CCF 官方 2026 英文征稿也明确此级别 [12,15]。官方范围包括移动感知、活动识别、可穿戴系统 [16]。 | 保留为完成补强后的可选尝试，不再围绕它倒推科研。现在没有可据以称其“低卷”“稳 B”的官方接受率证据。 |

**不把 Personal and Ubiquitous Computing（PUC）当作当然的 C 类退路。** 它的最新官方范围要求所有稿件有强人本、用户或设计视角，并列出参与式设计、田野用户研究等；超范围将直接退稿 [17]。当前纯算法/数据复用审计并不天然满足这个要求。

本轮不以影响因子、发文数或首次决定时间估算接收概率，也未取得可比较的真实接受率。合理的投入决策是先检验 RQ1 与 RQ2 是否还能得到具有解释力的稳定结果，再确定是否值得为期刊篇幅增加第二条独立复用链。

## 可核查引用

1. Yonatan Vaizman, Katherine Ellis, Gert Lanckriet. 2017. **Recognizing Detailed Human Context In-the-Wild from Smartphones and Smartwatches.** *IEEE Pervasive Computing*, 16(4):62–74. DOI: [10.1109/MPRV.2017.3971131](https://doi.org/10.1109/MPRV.2017.3971131). [作者官方 accepted PDF（含补充）](https://extrasensory.ucsd.edu/papers/vaizman2017a_pervasiveAcceptedVersion.pdf); [官方补充 PDF](https://extrasensory.ucsd.edu/papers/vaizman2017Pervasive_supplementary.pdf). 单位与时间戳说明见 accepted PDF 物理页 13。
2. Allan Stisen, Henrik Blunck, Sourav Bhattacharya, Thor Siiger Prentow, Mikkel Baun Kjærgaard, Anind Dey, Tobias Sonne, Mads Møller Jensen. 2015. **Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition.** *Proceedings of ACM SenSys 2015*, 127–140. DOI: [10.1145/2809695.2809718](https://doi.org/10.1145/2809695.2809718). [作者机构 PDF](https://pure.au.dk/ws/portalfiles/portal/93103132/sen099_stisenAT3.pdf).
3. Nils Y. Hammerla, Thomas Plötz. 2015. **Let's (not) Stick Together: Pairwise Similarity Biases Cross-Validation in Activity Recognition.** *Proceedings of ACM UbiComp 2015*, 1041–1051. DOI: [10.1145/2750858.2807551](https://doi.org/10.1145/2750858.2807551). [作者机构书目](https://eprints.ncl.ac.uk/216590). 本轮未取得可公开下载的官方全文 PDF。
4. Akbar Dehghani, Omid Sarbishei, Tristan Glatard, Emad Shihab. 2019. **A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows for Human Activity Recognition Using Inertial Sensors.** *Sensors*, 19(22):5026. DOI: [10.3390/s19225026](https://doi.org/10.3390/s19225026). [官方全文](https://www.mdpi.com/1424-8220/19/22/5026); [官方 PDF 入口](https://www.mdpi.com/1424-8220/19/22/5026/pdf). 本轮正文可读，PDF 端点的下载格式未被浏览解析器接受。
5. Hamza Amrani, Daniela Micucci, Marco Mobilio, Paolo Napoletano. 2021. **Homogenization of Existing Inertial-Based Datasets to Support Human Activity Recognition.** *NeurIPS Data-Centric AI Workshop 2021*. [会议官方 PDF](https://www.datacentricai.org/neurips21/papers/152_CameraReady_Camera_Ready.pdf). 属于 workshop 论文，不计作 NeurIPS 主会论文。
6. Hamza Amrani, Daniela Micucci, Marco Mobilio, Paolo Napoletano. 2025. **Leveraging dataset integration and continual learning for human activity recognition.** *International Journal of Machine Learning and Cybernetics*, 16:5213–5234. DOI: [10.1007/s13042-025-02569-1](https://doi.org/10.1007/s13042-025-02569-1). [开放全文](https://link.springer.com/article/10.1007/s13042-025-02569-1). 出版社页面提供 Download PDF，但本次 PDF 端点返回 404；正文与方法已可核查。
7. Otávio Napoli, Dami Duarte, Patrick Alves, Darlinne Hubert Palo Soto, Henrique Evangelista de Oliveira, Anderson Rocha, Levy Boccato, Edson Borin. 2024. **A benchmark for domain adaptation and generalization in smartphone-based human activity recognition.** *Scientific Data*, 11:1192. DOI: [10.1038/s41597-024-03951-4](https://doi.org/10.1038/s41597-024-03951-4). [官方全文](https://www.nature.com/articles/s41597-024-03951-4); [官方 PDF](https://www.nature.com/articles/s41597-024-03951-4.pdf).
8. Katie R. Bradwell, Jacob T. Wooldridge, B. Amor, et al. 2022. **Harmonizing units and values of quantitative data elements in a very large nationally pooled electronic health record (EHR) dataset.** *Journal of the American Medical Informatics Association*, 29(7):1172–1182. DOI: [10.1093/jamia/ocac054](https://doi.org/10.1093/jamia/ocac054). [官方全文](https://academic.oup.com/jamia/article/29/7/1172/6569865); [PMC PDF 入口](https://pmc.ncbi.nlm.nih.gov/articles/PMC9196692/pdf/).
9. Huatao Xu, Pengfei Zhou, Rui Tan, Mo Li. 2023. **Practically Adopting Human Activity Recognition.** *Proceedings of ACM MobiCom 2023*, 15 pages. DOI: [10.1145/3570361.3613299](https://doi.org/10.1145/3570361.3613299). [作者 PDF](https://dapowan.github.io/files/UniHAR.pdf).
10. Xiaoyuan Xie, Joshua W. K. Ho, Christian Murphy, Gail Kaiser, Baowen Xu, Tsong Yueh Chen. 2011. **Testing and validating machine learning classifiers by metamorphic testing.** *Journal of Systems and Software*, 84(4):544–558. DOI: [10.1016/j.jss.2010.11.920](https://doi.org/10.1016/j.jss.2010.11.920). [作者机构 PDF](https://www.cs.columbia.edu/wp-content/uploads/sites/7/2016/08/jss2011.pdf).
11. Hocine Attoumi, Achour Achroufene, Redouane Saifi, Lydia Souici, Djamila Boukredera. 2025. **Smartphone sensor fusion for joint recognition of human activity and behavioral context.** *Computing*, 107:194. DOI: [10.1007/s00607-025-01548-2](https://doi.org/10.1007/s00607-025-01548-2). [出版社页面](https://link.springer.com/article/10.1007/s00607-025-01548-2); [作者固定版代码](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/tree/6f46185013cfa568c6813e2ce55938abe7f0306b). 本轮可见摘要、元数据、参考文献和代码链接；出版社全文受订阅限制，未声称从公开页面完整阅读全文。
12. 中国计算机学会. 2026. **第七版《中国计算机学会推荐国际学术会议和期刊目录》正式版.** [官方发布页](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml); [CCF 人机交互与普适计算分类页](https://www.ccf.org.cn/Academic_Evaluation/HCIAndPC/); [原目录 PDF 的大学研究组镜像](https://scdm-shu.github.io/ccf/2026-CCF-Ranking.pdf). TPCI 在 PDF 物理页 62 的 B 类，PMC 在物理页 63 的 C 类；全文未检出 Sensors。官方页面搜索可读，直接打开受 405 限制。
13. Elsevier. 2026 年核查. **Pervasive and Mobile Computing: Aims and Scope.** [官方期刊页](https://shop.elsevier.com/journals/pervasive-and-mobile-computing/1574-1192).
14. MDPI. 2026 年核查. **Sensors: Aims & Scope.** [官方范围](https://www.mdpi.com/journal/sensors/about).
15. 中国计算机学会. 2026. **PCC 2026 Call for Papers.** [CCF 官方英文页面](https://hhme.ccf.org.cn/ZGTZ_PCC_Eng.html). 用于交叉核对 TPCI B 类，会议时间已经过去，不是当前投稿机会建议。
16. Springer Nature. 2026 年核查. **CCF Transactions on Pervasive Computing and Interaction: Aims and Scope.** [官方范围](https://link.springer.com/journal/42486/aims-and-scope).
17. Springer Nature. 2026 年核查. **Personal and Ubiquitous Computing: Aims and Scope.** [官方范围](https://link.springer.com/journal/779/aims-and-scope).

## 检索范围与限制

本轮是针对最接近主张的文献核查，不是穷尽式系统综述。没有据检索未命中作“首次提出”的判断，没有以单篇文章的存在预测期刊接受率。2026 年选刊范围与 CCF 状态按本次可见官方内容核对，提交前仍应再次查看期刊作者要求。
