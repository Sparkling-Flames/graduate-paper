期刊线独立核验：本轮复算代码与结果
日期：2026-12-03

用途
本包保存本轮新增审查的计算与完整结果。它重算已有保存预测，不训练模型；没有把事后分析称为预注册外验。报告见单独交付的 PDF。

固定来源
Sparkling-Flames/graduate-paper，codex/journal-confirmation-20261203
固定提交 67b5cb07cbeff96f22bf86f3a0432c2376e25ce5。
原始输入保留在该公开提交中。input_manifest.json 列出10个最小预测/索引输入及固定下载地址，避免混入后续仓库变化。

运行
Python 3.11 或更新版本，需要 numpy、pandas、scikit-learn、scipy。
本轮环境：numpy 2.3.5，pandas 2.2.3，scikit-learn 1.8.0。
这些包只用于保存预测的评分，不会重新拟合原版本模型。

1. 在解压目录运行 python fetch_inputs.py
2. 运行 python audit_saved_results.py
3. 运行 python extra128/analyze_extra128.py

结果
saved_prediction_audit.json：OPPORTUNITY 内外层分数与路由核验、分组效应、32种逐折策略事后评分；ExtraSensory 27种逐折策略评分与固定g比较。
extra128/extra128_metric_and_mixture_diagnostic.json：128树的accuracy与macro-F1效应、固定预测条件下按人重抽区间、平台分层与混合权重阈值。

解释要求
- 宏F1以先拼接目标窗、逐种子计分再平均为准。不能用逐折F1均值替代。
- oracle 是事后有限候选集合基准，利用外层标签定义，不能部署，也不证明总体最优。
- OPPORTUNITY两种验证路由到相同候选，逐窗预测相同；相对有限32策略的微小差值是不同聚合目标产生的技术细节，不是实质选型失败。
- 平台39.96%阈值固定所有拟合预测和平台内部混淆矩阵，仅重新加权评价窗口；没有改变训练平台构成，也不是新采集或部署阈值。
- accuracy区间是固定拟合预测的参与者重抽条件区间，不覆盖重训、数据集选择或新采集的不确定性。
- 新诊断保留原macro-F1主指标，不以它们筛选新主指标。

本包不含传感原始数据、无线标识或坐标。输入预测和索引来自上述公开仓库。
