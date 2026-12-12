# 同一批原始录制怎样进入两个名称不同的留一库实验

## 图 9 的作者实现

Moura 与 Borin 在 SwAV-HAR 技术报告第 4.1 节（印刷页 11–12）明说 HAPT 是 UCI-HAR 的扩展，并列出新增姿态过渡、自定义七类映射及 70/20/10 切分。第 4.6.1 节区分冻结主干、全量微调和从头训练。图 9（印刷页 32）把留一库解释为迁移到目标域，并指出 HAPT 上冻结后微调的提升较突出。上述方法、结果及结论段没有报告将这两个名称按采集源合并留出，也没有给出两视图之间的录制或采样点交集。[作者技术报告](https://ic.unicamp.br/~reltech/PFG/2026/PFG-26-02.pdf)

固定作者仓库版本为 `09cb25277f185b0701f4960a3b3704c0609025de`。脚本将 `hapt, realworld_thigh, realworld_waist, wisdm, uci, motionsense, kuhar` 分别作为目标，仅按名称排除当前目标，从其余各项读取 `train.csv` 并纵向合并。HAPT 的默认根目录单独设为 `/workspace/src/datasets`，UCI 来自 DAGHAR 标准视图。合并时不会拿受试者、录制或原始采样点做跨视图比较。脚本允许跳过缺失的源文件；固定版本有两折配置，但其仓库树里未见这两折实际运行的 merged_train.csv 或检查点。因此可复算公开完整输入和配置，无法从这份仓库逐批审计历史服务器作业。[LODO 脚本](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/scripts/run_lodo.sh#L203-L279) · [HAPT 折配置](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/configs/_lodo_hapt.yaml) · [UCI 折配置](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/configs/_lodo_uci.yaml)

HAPT 代码先排序 30 位用户，训练取 1–21，验证取 22–27，测试取 28–30，70% 指受试者。预训练合并表带有源活动标签，脚本据此打印源类别数，原型数单独指定，训练损失来自不同增强视图间的原型指派。公开预训练配置只传入合并的源训练表。目标活动标签用于下游分类训练和评估，目标测试标签未送入该自监督损失。这里可证实的是预训练输入可能从另一份版本重新取得目标测试的原始信号。[HAPT 划分](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/src/datasets/standardize_hapt.py#L114-L137) · [训练入口](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/train.py#L129-L141) · [实际损失](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/src/training/trainer.py#L96-L137)

我从本轮逐窗原始采样点交集表按测试折重新分组，并计数 `n_seen > 0`。每个受影响窗口至少有一个所覆盖的原始采样点也在另一视图的训练窗中。变换、过滤和窗边界可以不同。

| 目标测试视图 | 其他视图的训练源 | 测试人 | 与源训练有帧交集的目标测试窗 |
| --- | --- | --- | --- |
| 作者自制 HAPT | DAGHAR UCI | 28、29、30 | 424/570（74.4%） |
| DAGHAR UCI | 作者自制 HAPT | 1、4、8、9、21、24 | 564/690（81.7%） |

以窗口计，前向 570 个均来自源训练出现过的人；反向 564 个来自源训练出现过的人。两折能回答按数据集名称留出后的表现。若要描述未见录制、未见参与者的外推能力，需要根据研究问题保护对应单位。图 9 的全量微调与从头训练还用目标训练集，两者在 HAPT 的原文准确率分别为 0.923 与 0.921，在 UCI 为 0.970 与 0.967；其差异大小和符号需要用控制训练样本量的重新训练估计。[逐窗输入](../experiment/raw_overlap.csv.gz) · [源侧可保留样本计数](../experiment/lodo_source_counts.csv) · [图 9](https://ic.unicamp.br/~reltech/PFG/2026/PFG-26-02.pdf#page=33)

## 独立团队已发表的直接先例

Saeed、Ungureanu 与 Gfeller 的《Sense and Learn》发表于 *Machine Learning with Applications* 6（2021），100152。作者稿图 4 对五个数据集分别作为迁出、迁入做矩阵对照，图 5 做少样本迁移。图 5 所在章节明确陈述以 UCI HAR 训练 Sensor Blend 后转到 HAPT，在每类 5 个和 10 个标签时，加权 F 分别从 0.59 提高到 0.68、从 0.72 提高到 0.78。这是发表于期刊的具体研究结论。[正式论文](https://doi.org/10.1016/j.mlwa.2021.100152) · [作者稿图 4–5 及正文](https://research.tue.nl/files/312245427/2009.13233v2.pdf#page=20)

作者稿第 4.2 节写明按人随机 70% 训练、30% 测试，再从训练中取 20% 验证，迁移实验的自监督预训练也只用源训练集。其 UCI HAR 窗长 400 点，HAPT 窗长 200 点，50% 重叠。另有五折按人划分的库内稳健性分析。核查材料给出了划分原则，未给出上述跨库少样本图的两份逐人名单或是否使用共享拆分映射。两库完全可能同步留出同一组人，此时可实现源训练与目标测试受试者零交集。不能把本轮 SwAV 的重合比例移植到该论文，也不能把两队论文说成两个已经证实的泄漏案例。[作者稿实验定义](https://research.tue.nl/files/312245427/2009.13233v2.pdf#page=14)

审稿意见可落在三项证据上：两库的亲缘已公开；按名称留出会在一份公开且可重建的双向评测中暴露目标测试原始采样点；独立团队的期刊实验说明这对源库和目标库确实被用来论证迁移。可发表工作需要说明何种留出规则能够改变推断，并衡量替换为隔离规则的代价。新颖性主张应落在明确的评测、逐窗结果及校正实验上。
