# 移动 IMU 去重力加速度的单位核验与复核

**期刊研究分支** · 本分支研究公开移动传感数据中的 g 与 m/s² 核验。本科知识蒸馏课题的排期、训练和交付分别见[毕业论文主分支](https://github.com/Sparkling-Flames/graduate-paper/tree/main)和[任务 #112](https://github.com/Sparkling-Flames/graduate-paper/issues/112)。

## 实验与文档导航

| 要回答的问题 | 阅读入口 |
|---|---|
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
