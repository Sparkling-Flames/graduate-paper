# 期刊研究独立复审与本科换库决策

审查日期：2026-12-02。研究快照：[5fb32c4](https://github.com/Sparkling-Flames/graduate-paper/commit/5fb32c4f0a755146ff0dedc12738dcefa375ed22)，原分支 codex/inverse-review-20261202。本目录只新增审查材料与验证程序，历史实验保持原样。

## 核心决定

**继续期刊主稿；调整贡献中心，不因本科换视频数据集而换题。** 当前最有价值的贡献是：同一多模态特征表中，不同特征来自不同时间范围或来源层级，辅助模态的共享来源会改变另一模态预处理的评价。单位提供可核查的物理参照，配对交换定位现象，重新分配音频与恢复来源检验后果。

我的审稿判断是：按深入实证与评估诊断论文来写，有值得送审的核心；按通用自动审计、普遍选模规律或稳定提高部署准确率来写，目前证据不足。工作量已够，缺的是收敛、明确效应口径和一次有可能否定主张的确认。

本科建议保留现有 UCI/MotionSense 结果，在导师资源允许时先做 RLVS 视频试点，再用可取得原版的 RWF-2000 验证。现有过拟合和 KD 收益不稳不构成数据集损坏的证据。反向动作另作第二项目；对时和选示范者均尚不能各自承担一篇成熟论文。

本次实际执行了：逐种子与逐事件结果复算、两个 MotionSense 外部案例的保存预测重评分、原盲列规则的构造反例、重采样滤波支持脉冲检查、XD 官方代码和文本清单核查。没有新训练原模型，没有读取新的真实视频或 XD 特征数组，没有新增独立采集。原始 ExtraSensory 缓存不在本环境，涉及该缓存的进一步训练留在下一轮协议中。

## 一、哪些主张已经站得住

### 1. 有增量的不是随机划分高分，而是跨模态的评价干扰

按录制或试次分组早已有研究 [1]。本项目的增量在于：固定真实测试动作，匹配训练人数、活动与训练窗数，只改变来源分配，能定位音频而非纬度主要改变单位评价。音频交换四个条件下改变换算收益 7.61–12.94 个百分点；纬度只为 −0.35 至 +0.45。

六个来源组合人为拼接了同人同活动的不同录制模态，属于受控诊断，不能直接当自然部署性能。后续曝光曲线仅使用原配完整真实行；共享录制比例从 0% 到 100% 时，换算收益从 +1.764 变为 −3.271 个百分点。这消除了“现象仅由混合样本产生”的一个重要替代解释。约 25% 的交点依赖具体分配，不是可推广的危险阈值。

### 2. 效应、固定选择代价、独立选模收益必须分开

以下 F1 为百分数，差值为百分点；由原始逐种子 CSV 独立重算。

| 模型与重复数 | 共享录制：原尺度 / 统一 g | 另一录制：原尺度 / 统一 g | 换算收益的变化 | 根据共享条件平均分固定选择后的回顾性代价 |
|---|---:|---:|---:|---:|
| 8 棵树，20 种子主实验 | 94.206 / 90.935 | 34.635 / 36.400 | +5.035 | 1.764 |
| 128 棵树，5 种子 | 98.904 / 96.542 | 46.378 / 46.464 | +2.448 | 0.086 |
| RBF SVM，1 次确定性拟合 | 44.845 / 48.236 | 33.665 / 37.149 | +0.094 | 0 |
| RBF，按平台训练集标准化 | 47.745 / 47.745 | 37.708 / 37.708 | 0 | 0 |

5.035 是两种评估条件下处理收益的差中差。1.764 是同一个探索性队列中两个固定选择的均值差，不是验证集选方法、独立测试集兑现后的前瞻性收益。如果逐种子用目标测试分数挑最优编码作 oracle，又得到 2.006；这个后验量不能替代 1.764 来扩大收益。主表同时保留 RMS 等普通候选，不能把原尺度/g 二选一结果改写成胜过全部预处理。

大树模型的平均新录制收益近乎为零，SVM 不翻转，是正文所需的适用边界。分类器分数不是单位语义的裁判；原发布有单位说明时，两种数值尺度都可正确。

### 3. 外部证据需要分类型

| 证据 | 实际支持 | 不支持 |
|---|---|---|
| ExtraSensory 已发表特征流程的子样本回放 | 自然存在的整段音频摘要复用及其受控评价后果 | 全体数据、全部学习器必然翻转 |
| MotionSense 独立采集上的开场姿态复制和混合发布来源 | 同一种机制可在独立采集上构造并观察；排除一对真实重复后仍有交互效应 | 原始 MotionSense 官方流程自然这样复制姿态或混用单位 |
| 真实六类 MotionSense 3NN 项目回放 | 真实训练副本、特征几何与预测后果 | 发现重复必然改变单位排序 |

第三类从 331,419 个保存预测独立复算：去副本前 SI 相对 g 的准确率差为 +2.2301 pp，去副本后 +2.3074 pp，变化只有 +0.07724 pp，排序不变。这里比较全部用 g 与全部用 SI，二者均有合法单位；在未标准化的欧氏距离中，它改变加速度坐标的权重。它不能写成“统一混合单位纠错”的外部胜例。

## 二、本轮比本地评审新增的三条实质意见

### A. 84 帧匹配了每行预算，未匹配单次拟合的全部独特材料

原实验有 A/B/C 三块真实音频，各 84 帧。复制方案在一次轮换中把 A 摘要给全部三窗；分别取帧方案给三窗 A/B/C。两法每行都是 84 帧、52 维，三个轮换合计也都使用同一材料池。但是一段完整三窗录制在单次拟合中分别涉及 84 与 252 个独特帧。共同背景录制的三个窗全部用于训练，这个信息预算差实际存在。

因此实验支持“时间聚合与分配方案改变评价”，不能写成“所有信息完全相同，只去掉精确重复”。在同一 1,236 个测试窗上，新录制 g 分数从整段摘要 37.005% 到按窗音频 36.679%，并未提高；按窗后共享录制与新录制仍差 22.355 pp。恢复处理排名不等于消除所有录制依赖，更不等于改善部署准确率。

### B. 原始加速度支持还通过滤波跨越窗口边界

原代码先对整段 12 秒执行低通重采样，再切 4 秒窗。独立脉冲探针显示，3.99 秒的一个源样点影响输出索引 70–89，跨第 0 和第 1 窗。输出索引不重叠，不能推出底层输入支持完全不重叠。

这没有否定音频交换效应：固定加速度只换音频的对照仍有效。应修正文案，并在关键修复对照中先切原始支持再独立插值与重采样，或显式隔离滤波边界。探针运行于 SciPy 1.17.0，旧实验报告 1.11.4；代码顺序上的问题明确，精确索引应在旧环境复核。没有必要重跑所有历史探索。

### C. 盲列多数票不能确立物理来源，且对冗余特征表示不稳定

本次调用原封不动的 blind_groups 函数，用 AST 单独提取它，构造 48 行、16 个录制组、8 个日期组的嵌套数据。真实含义只用于评分，算法不接收组名。

| 构造操作 | 输出 | 对真实录制的误连 |
|---|---|---:|
| 两个录制重复特征，一个日期重复特征 | 录制分组 | 0 |
| 加入三个完全相同的日期列副本 | 仍为录制分组，副本被去重 | 0 |
| 加入三个日期列的可逆线性重编码，不增加分组信息 | 改选日期分组 | 72 对 |
| 在原表增加一条各列唯一的独立样本 | 整张表拒判 | 既有 48 行也不再处理 |

这是构造压力测试，不是新增真实外部复现，也不估计自然发生率。它说明“多个列投同一票”不等于多个独立证据。原规则只消除了数值完全一致的列，未消除同一信息的重编码。

已知 52 个音频字段判等恢复 1,036/1,036 组的结果仍然成立。盲多数票应降为调查工具；正文可保留日期误连的已有反例。本项目应借鉴数据库中成熟的分区与函数依赖发现 [2]，先保留多个重复结构和包含关系，再用发布说明/时间戳判定其物理含义。不能仅靠数值确定一个组究竟是录制、一天还是一个视频视角；“再做一张盲表”也不能消除这个不可辨识性。

## 三、建议的主稿框架

暂定标题：**共享上下文如何改变传感器预处理的评价：多模态活动识别中的配对审计**。

英文工作题目：**When Shared Context Changes Preprocessing Rankings: A Controlled Study of Multimodal Activity Recognition**。

| 研究问题 | 主文证据 | 边界 |
|---|---|---|
| RQ1：单位合法性与下游分数为什么会分离？ | 发布溯源、单位参照、原尺度/g/RMS、尺度不变性对照 | 分数不能决定物理语义，普通标准化须作强基线 |
| RQ2：哪一路来源共享改变评价？ | 同测试动作配对交换、音频/纬度拆分、原配真实行曝光曲线 | 干预定位限于当前特征化，不宣称音频语义普遍有害 |
| RQ3：重新定义时间支持、恢复来源能解决什么？ | 84 帧分配、已知字段判等、按真实/恢复来源分组、错误与拒判案例 | 聚合与分配同时变化；盲规则不自动确定来源语义 |
| RQ4：效应对学习器、采集与真实项目有何边界？ | 128 树/SVM、MotionSense 受控迁移、真实重复负结果 | 不强求外部排名翻转，不称已获得普适选模收益 |

写作顺序为：实际复用中的单位疑问 → 同测试动作上评价翻转 → 定位共享来源 → 改变聚合/分配 → 恢复来源与分组 → 失败和适用边界。自动单位核验作为物理参照、接入流程和补充实证，不再与多模态审计争夺两套并列“主算法”。若坚持以单位检测为题，应大幅减少不直接回答该问题的多模态内容。

工作量已经足够成稿。创新在相对于已有分组评估多回答了“哪一路、通过哪种生成步骤、会改变什么研究判断”。故事可以讲好，但结论必须停在这些实际回答上。

## 四、其他方向重新排序

**反向动作保留第二。** 同学习器 ET 下，物理增强相对真实训练在 OPPORTUNITY、CMU 冰箱、CMU 瓶盖均有益；跨厨房排名变化比较了不同表示与分类器，不能据此宣布物理反演失效。完整物理反演相对仅翻角速度的增量为 +5.82、−3.43、+1.03 pp；下一轮应问何时需要时序，何时方向统计已足够。

UTD 最新结果已经否定旧的“路径闭合导致方向无法迁移”解释：平均角速度原型在两个来源方向、所有留出人和两示范者组合中均正确识别 64 个画圈事件。有向骨架面积也保留方向。旧的 0/32 应归为特定表示失败，不应继续写作动作本体结论。

**示范者选择并入第二项目。** CMU 瓶盖模板 40.8% 的换人翻转率对应预测不稳，真实动作只有 23 次。对二分类，翻转率可精确写成 2k(n-k)/[n(n-1)]，并不是独立的人体机制证据。现有四标签互验选法在 OPP、CMU 冰箱与瓶盖都未超过对应最佳固定方法。下一步比较“第二个人、同人的第二次执行、真实反向标签”的边际价值。

**对时降为小规模反驳实验。** 汇总真配对胜率在半/整/1.5 周期为 86.72/57.52/87.74%，但跑步为 53.76/53.23/60.75%；它是判别器排序胜率，不是恢复时钟的准确率。周期模糊已有直接先例 [3]，腕踝固有相位又不等于时钟偏差。只有加入整周期困难负例、与直接估时差基线比较，并在未见人上改善毫秒误差或拒判风险，才有新的独立论文理由。

## 五、本科换库如何执行

现有仓库是 CPU-only 惯性 1D CNN：学生 406/1,126/3,526 参数。UCI 默认 CE 教师 KD 的最佳验证成绩并不稳定优于 CE/LS；特定宽度的 LS 教师诊断相对直接 LS 有 +0.8101 pp。MotionSense 的 CE 教师 KD 在 best160 相对直接 LS 仅 +0.1674 pp。这些均为开发划分，保留测试集仍未读取。

这说明教师、训练目标和选模条件值得诊断，不能推导 UCI/MotionSense 不可用。换视频是任务管线迁移，预训练编码器、抽帧、时间建模和来源分组都需变化。导师有数据、教师或代码经验，会降低迁移成本；这才是积极试点的合理理由。

| 数据 | 已核定事实 | 决策 |
|---|---|---|
| RLVS | 2,000 短片，1,000/1,000 二分类，原论文 VGG16+LSTM [4]；未核定唯一官方固定 split | 第一探索；先固定 clip/source 清单 |
| RWF-2000 | 2,000 个 5 秒监控短片，1,600/400；作者当前因隐私撤下视频 [5] | 导师有可用原版时作第二验证 |
| Hockey Fight | 1,000 序列，冰球打斗二分类 [6] | 检查实现，不承担广泛泛化结论 |
| OWF | 旧库 600 短片；2026 正式论文 30,600，新增 30,000 监控全为正常；原视频不公开 [7] | 版本与获取成本高，不作为首个试点 |
| XD-Violence | 4,754 未裁剪视听视频，弱监督时序检测；有预提取特征，原方法已含蒸馏 [8] | 对期刊外部机制核查更合适；本科要另核任务范围 |

RLVS 试点先固定视觉编码器和抽帧规则，只比较教师、CE 学生、LS 学生、KD 学生，保持预算与验证选模一致。同一原视频的帧/片段/增强留同侧。先用一个种子检查实现，再用预定三种子比较，不重复换划分追正收益。报告参数与完整推理路径的延迟、内存；若只压缩预提取特征后的头部，不宣称端到端视频系统已轻量化。期刊不随这次本科试点转题。

## 六、本轮从视频方向找到的具体外部线索

官方 XD 代码与清单固定到 f846d8cfc454943ec165bd2489b71e7dc0a1064d。本轮只读取文本。

- 训练 3,954 音频对应 19,770 RGB crop；测试 800 对应 4,000。每 clip 五个 crop，23,770 次按 index//5 共享音频的配对文件名均吻合。
- 完全相同 clip ID 跨官方 train/test 为 0。这是“存在共享但划分合法”的负对照。
- 184 个源文件名前缀跨两侧共有，533/800 测试 clip 的前缀训练已见；其中 89 个前缀形如 YouTube ID。前缀不等于经原素材核实的来源身份；相同电影的不同片段也不自动构成错误划分。
- 2,396 个训练、495 个测试文件名可解析完整时间段，其中两对提示同源时间重叠：City.of.God.2002 为 17 秒，Taken.3.2014 为 11 秒。实际素材和特征尚未核实，不能称已确认重复、标签冲突或指标影响。

XD 的原论文视觉支持约 0.667 秒，音频 960 ms，结束时间对齐 [8]。它有多个值得区分的来源层级：空间 crop、片段、原视频、时间区间。下一步检验规则能否分清合法共享、来源相关和真正跨划分内容重用，比简单寻找另一张会翻转的表更有价值。我们已经看过清单，因此下一轮只能称“规则冻结后的外部特征检验”，不能称全数据集未见的预注册发现。

## 七、推进与投稿取舍

1. 立即按本次复算修正主表、84 帧预算说明、输出窗/源支持措辞和盲投票定位。整理三项主贡献，开始主稿。
2. 恢复缓存后只做关键的分窗滤波对照。若改后主效应仍在，机制更稳；若显著收缩，就把共享通道从音频单因子改成生成管线的多来源耦合。
3. 先核 XD 两对具体素材/特征和官方合法 crop 共享，再决定是否开展外部识别比较；不先下载全库训练大模型。
4. 若宣称帮助选预处理，增加内层选法、外层独立记录兑现的实验；若只发表机制案例，不把这项扩大成必需的庞大工程。
5. 本科独立做 RLVS 试点；反向动作独立保留；对时与选人不抢主稿预算。

投稿判断：本稿现在有合理的专业期刊目标，但不足以承诺 CCF B。可按完整、可复核的 C 类候选稿标准推进；是否录用不能由实验数量或 AI 用了几天决定。Pervasive and Mobile Computing、Pattern Recognition Letters 在本轮核对的 CCF 官网目录列为 C，前者更自然承接移动传感与实证管线，后者要求把方法洞见写得足够集中。这个排序是稿件结构与额外工作成本判断，不是可核定的接收率排序。未取得可比官方接收率，不能宣称某刊“不卷”或“保底”。

## 文件与复算

- [机制审计](mechanism/MECHANISM_REVIEW.md)：逐种子主表、84 帧预算、滤波支持。
- [支线审计](secondary/REVIEW.md)：反向动作、对时、示范者与楼梯边界。
- [视频数据审计](video/review_notes.md)：任务、访问、版本和完整文献。
- [下一轮协议](NEXT_PROTOCOL.md)：区分已完成、待核素材与待运行识别实验。
- [盲投票构造反例](blind_vote_stress.csv) 与 [外部预测复算](external_verification.json)。

复算命令从仓库根目录执行：

    python studies/deep_review_20261202/check_blind_vote.py
    python studies/deep_review_20261202/recompute_external.py
    python studies/deep_review_20261202/mechanism/recompute_audit.py --repo . --out studies/deep_review_20261202/mechanism
    python studies/deep_review_20261202/secondary/audit_secondary.py
    python studies/deep_review_20261202/video/fetch_xd_manifests.py --directory /tmp/xd-review-manifests
    python studies/deep_review_20261202/video/audit_xd_manifest.py --directory /tmp/xd-review-manifests

只需 numpy/pandas/scipy；XD 清单审计只需 Python 标准库。抓取程序固定官方提交并核对 SHA256。以上复算不训练模型；短脚本不构成新增独立采集证据。

## 原始文献与官方来源

1. Sebastian Scheurer, Salvatore Tedesco, Brendan O’Flynn, Kenneth N. Brown. 2020. Comparing Person-Specific and Independent Models on Subject-Dependent and Independent Human Activity Recognition Performance. Sensors, 20(13), 3647. DOI: 10.3390/s20133647. [官方全文](https://www.mdpi.com/1424-8220/20/13/3647)；[PDF](https://www.mdpi.com/1424-8220/20/13/3647/pdf)。
2. Thorsten Papenbrock, Jens Ehrlich, Jannik Marten, Tommy Neubert, Jan-Peer Rudolph, Martin Schönberg, Jakob Zwiener, Felix Naumann. 2015. Functional Dependency Discovery: An Experimental Evaluation of Seven Algorithms. Proceedings of the VLDB Endowment, 8(10). [作者机构 PDF](https://hpi.de/oldsite/fileadmin/user_upload/fachgebiete/naumann/publications/PDFs/2015_papenbrock_functional.pdf)。
3. Robert V. Schulte, Erik C. Prinsen, Leendert Schaake, Jaap H. Buurke. 2022. Synchronization of wearable motion capture and EMG measurement systems. IEEE International Conference on Rehabilitation Robotics (ICORR). DOI: 10.1109/ICORR55369.2022.9896587. [作者机构 PDF](https://ris.utwente.nl/ws/portalfiles/portal/287498870/10.1109_icorr55369.2022.9896587.pdf)。
4. Mohamed Mostafa Soliman, Mohamed Hussein Kamal, Mina Abd El-Massih Nashed, Youssef Mohamed Mostafa, Bassel Safwat Chawky, Dina Khattab. 2019. Violence Recognition from Videos using Deep Learning Techniques. IEEE Ninth International Conference on Intelligent Computing and Information Systems (ICICIS), 79–84. DOI: 10.1109/ICICIS46948.2019.9014714. [官方出版页](https://ieeexplore.ieee.org/abstract/document/9014714)；[作者机构元信息](https://scholar.asu.edu.eg/handle/123456789/190850)。未核定开放官方 PDF。
5. Ming Cheng, Kunjing Cai, Ming Li. 2021. RWF-2000: An Open Large Scale Video Database for Violence Detection. 2020 25th International Conference on Pattern Recognition (ICPR), 4183–4190. DOI: 10.1109/ICPR48806.2021.9412502. [作者稿 PDF](https://arxiv.org/pdf/1911.05913)；[作者库当前访问说明](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)。会议名含 2020，正式出版 2021。
6. Enrique Bermejo Nievas, Oscar Deniz Suarez, Gloria Bueno García, Rahul Sukthankar. 2011. Violence Detection in Video Using Computer Vision Techniques. Computer Analysis of Images and Patterns (CAIP), LNCS 6855, 332–339. DOI: 10.1007/978-3-642-23678-5_39. [官方出版页](https://link.springer.com/chapter/10.1007/978-3-642-23678-5_39)。未取得开放官方全文 PDF。
7. Meng Tan, Rongqin Liu, Shengkai Zhou, Qingxiao Zheng, Ling Lin. 2026. GVD: general violence detection via semantic differentiation and orthogonal supervision. Scientific Reports, 16, 19510. DOI: 10.1038/s41598-026-50832-4. [官方开放全文及 PDF 入口](https://pmc.ncbi.nlm.nih.gov/articles/PMC13287568/)。
8. Peng Wu, Jing Liu, Yujia Shi, Yujia Sun, Fangtao Shao, Zhaoyang Wu, Zhiwei Yang. 2020. Not only Look, but also Listen: Learning Multimodal Violence Detection under Weak Supervision. Computer Vision–ECCV 2020, Part XXX, 322–339. [作者官方 PDF](https://roc-ng.github.io/XD-Violence/images/paper.pdf)；[官方项目](https://roc-ng.github.io/XD-Violence/)；[核查代码快照](https://github.com/Roc-Ng/XDVioDet/tree/f846d8cfc454943ec165bd2489b71e7dc0a1064d)。
9. 中国计算机学会。CCF 推荐国际学术刊物目录，2026-12-02 查询。[人机交互与普适计算](https://www.ccf.org.cn/Academic_Evaluation/HCIAndPC/)；[人工智能](https://www.ccf.org.cn/Academic_Evaluation/AI/)。此项为等级归类官方依据，不是接收率来源。
