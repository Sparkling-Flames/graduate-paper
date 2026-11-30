# 相同复核量下的错误比较

每条真实录制提交两份编码，SI 和 g。每种方法在这一混合队列的前 k 份自动运行，剩下的送人工。取同意整批选择的子批数降序，再按距 UCI 源参照的距离升序排序。先按录制键和编码键建立稳定索引，再用种子 917 给每份提交分配随机票号；各方法共享票号且仅用它打破前两项的精确并列。两种编码的目标决定不进入排序。主点为最接近提交数 13/17 的整数，恰半时向上取整。

完整曲线在 risk_coverage_all_k.csv，包含从 0 到所有提交数的每个整数预算。auto_error 用自动数作分母，submission_error 用入队数作分母。si_wrong 为合规 SI 被误乘 9.80665，g_wrong 为原 g 应乘而未乘；另列两类实际自动数。零个自动决定时条件错误率留空。同目录的 plot_curve.py 可将两类自动错误数随人工复核量的变化画成 risk_coverage.png，竖线为事前主预算。budget_ranges.csv 逐段列出相对另一方法不增加 g 漏转、减少总错而不增加 g 漏转，以及减少 SI 误放大而不增加 g 漏转的全部正整数预算区间。

person_pairs.csv 与 equal_person_bootstrap.csv 以已知真实参与者为单位。每位参与者的配对差为“基线误判数减比较方法误判数”除以其两种编码的总提交数；SI、g 单列时分母相应改为此人该编码的提交数。正值为获益、负值为受损。共享人等权，固定当前队列已经产生的决定，按人带放回抽样 10,000 次，报告均值差的百分位 95% 区间。它量化这批固定决定在人员组成变化下的不确定性；重新拟合规则、在每次抽样中重排全局队列的风险属于其他推断对象。身份未知行纳入全队列和所有可用子组，不把它们合并成一个虚构参与者。

subgroups_global_choice.csv 的各分组均沿用全队列实际已选的记录。within_activity_reallocated.csv 独立展示每个活动自行取得 13/17 自动预算后重新排序的结果。以原活动 still 定义协议静止，以既有 UCI 训练库角速度阈值标记实测低运动。record_pairs.csv 保留同一录制中 SI、g 各自是否入选以及自动错误。policy_counts.csv 另列预先固定的“四子批全同意且距离不超过 ln 2”判定、全量强制判定以及队列主点，三者均使用相同源参照。

运行 `python -B studies/journal96/har_pmd/queue_analysis.py EVALUATION_DIRECTORY OUTPUT_DIRECTORY --metadata MANIFEST.csv`。清单使用原始录制名映射 record、activity 和 environment。输入为 evaluate.py 输出的两张表，程序不改写输入。
