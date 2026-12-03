# 期刊研究｜多模态活动识别中的预处理评价

当前研究进度见[期刊研究框架](studies/imu_next/paper_outline_zh.md)。[OPPORTUNITY 公开流程外验](studies/opportunity_rank_20261203/README.md)已完成。4 人、20 场日常活动的 28,440 个外层窗上，同场与另场验证五折均选 RMS；与 ExtraSensory 的排名翻转形成对照。

**训练时听过的声音，会给两种加速度处理各加多少分？** 在 ExtraSensory 的 55 人、1,236 个相同测试窗上，8 树模型中，复用训练音频使保留发布尺度与统一 g 的宏 F1 分别提高 33.38 和 26.44 个百分点。两种处理都受益，加分差距改变了排名。按平台标准化的 SVM 中，两种处理各提高 5.89 点，排名保持不变。[历轮实验复盘与逐类结果](studies/cross_study_brainstorm_20261202/reassessment_20261203/README.md)

同一研究还检查了只换算 Android 训练数据对 iPhone 预测的影响、SHL 相邻 Wi-Fi 更新能否互换，以及按不同验证方式选出的处理在第三次录制上相差多少。[实验索引](studies/deep_review_20261202/INDEX.md) · [期刊研究框架](studies/imu_next/paper_outline_zh.md)

单位核验给主线提供物理参照。少标注的相反动作迁移有独立的研究问题与实验。知识蒸馏材料见[毕业论文主分支](https://github.com/Sparkling-Flames/graduate-paper/tree/main)和[任务 #112](https://github.com/Sparkling-Flames/graduate-paper/issues/112)。

## 2026-12-03 独立复核与新增实验

本轮独立复算固定上下文和外层选择结果，补做 SHL 的 GPS × Wi-Fi 训练通道交叉实验，并追查完整无线测量与六列特征各自的时间来源。结果支持继续形成一篇范围明确的实证稿件；平台构成会改变排名表述，固定 g 已接近外层选择策略，SHL 提供了有解释力的边界。[完整结论、论文框架与后续优先级](studies/journal_confirmation_20261203/README.md) · [主要结果图](studies/journal_confirmation_20261203/confirmation_results.png) · [实际重训与原始来源核查](studies/journal_confirmation_20261203/shl/AUDIT_REPORT.md)

## 实验与文档导航

| 要回答的问题 | 阅读入口 |
|---|---|
| 少标注的相反动作生成值得继续吗？原先的失败解释能否复现和推翻？ | [独立审稿、低预算验证与第二厨房](studies/inverse_review_20261202/README.md) |
| 四条公开传感数据关系的先导结果是什么？ | [原始发现与协议（保留原结论）](studies/journal_discovery_20261202/README.md) |
| 同一批测试窗中，共享录制会改变单位处理的排名吗？完整多模态模型与普通归一化如何比较？ | [对 Pro 的独立复核与同人同活动配对实验](studies/imu_next/review_20261202/README.md) |
| 真实导出查完来源后还剩多少文件？已发表的多模态分类器对单位和划分有多敏感？ | [新导出链与 15 类分类重放](studies/imu_next/README.md) |
| 真实发布中单位在哪里丢失、是否已经影响下游特征？ | [同包双单位、下游特征重放与公开文件核验](studies/imu_intake_audit/README.md) |
| 去均值与来源借用各自解决什么、组合是否仍有增量？ | [最新交叉验证、反例与研究判断](studies/imu_validation_dec/README.md) |
| Pro 当时提出了什么、在哪些实验上成立？ | [原版 19 页报告](studies/journal_expansion_20261201/journal_direction_review_20261201.pdf) · [扩展实验归档](studies/journal_expansion_20261201/README.md) · [参考文献](studies/journal_expansion_20261201/REFERENCES.md) |
| 陀螺仪是否优于强加速度单路基线？ | [跨库同模型对照](studies/codex7_20261201/README.md) · [SHL 冻结外验](studies/codex7_20261201/external/README.md) |
| 能否比查版本多发现真实错误？ | [两份真实发布物与腕表配置核对](studies/codex7_20261201/release_audit/README.md) |
| 单位决定对后续识别有什么影响？ | [HAPT 六个冻结模型](studies/codex7_20261201/downstream/README.md) · [MotionSense 时段留出](studies/codex7_20261201/downstream/motionsense/README.md) |
| 原有规则与复核预算怎样设定？ | [早期外库实验](studies/journal96/README.md) · [HAR-PMD 协议与逐项分析](studies/journal96/har_pmd/README.md) |

各阶段目录保留当时的协议、代码、结果和决定。比较不同报告的数字时，请先对齐物理录制数、单位编码、自动处理份数和分组方式。多份编码、同日多部位以及同一模型的多个预测窗口均可能来自同一次运动。
