# 期刊研究框架｜伴随信号如何改变加速度预处理的评价

研究问题是，在同一批动作上比较两种加速度处理时，训练中用过的音频会给两种处理各增加多少分？两者得到的额外分数不同时，验证集可能选出不同的处理。单位来源为这个比较提供可追溯的物理参照。[历轮研究复盘](../cross_study_brainstorm_20261202/reassessment_20261203/README.md)

| 问题 | 对照与目前得到的答案 |
|---|---|
| 为什么选加速度单位做比较？ | ExtraSensory 原始数据中 iPhone 用 g、Android 用 m/s²，官方派生特征统一为 g。60 人各抽一段均能对上平台约定。MotionSense 的 75 段录制也有各自合法的原版 g 与派生 SI。单位可以通过发布说明和波形核验，分类成绩用于评价其识别后果。[单位核验](../imu_intake_audit/README.md) · [两份真实发布](../codex7_20261201/release_audit/README.md) |
| 熟悉音频改变了哪一种处理的分数？ | 55 人、1,236 个固定测试窗上，保留发布尺度与统一 g 两种处理分别固定自己的模型。8 树使用训练见过的同段音频时，宏 F1 分别提高 33.38 和 26.44 点。按平台标准化的 SVM 则各提高 5.89 点。逐类计算表明，8 树和 128 树的 15 类均为发布尺度受益更多。[逐类分解](../cross_study_brainstorm_20261202/reassessment_20261203/class_gains.csv) |
| 变化是否只发生在需要换算的手机上？ | 32 人的 820 个 iPhone 窗原本就用 g，相同音频条件下两套方案的测试输入逐项相同。仅换算 Android 训练数据，8 树对 iPhone 的统一单位收益在同段未见音频时为 +4.40 点，换为训练用过的块后为 −3.83 点。这个训练端对照是事后分析。[原始片段重放](../cross_study_brainstorm_20261202/reassessment_20261203/iphone_raw_replay.csv) · [按人区间](../cross_study_brainstorm_20261202/reassessment_20261203/iphone_intervals.csv) |
| 换一个来源，模型实际看到的内容改变多少？ | MotionSense 的受控姿态置换中，两种加速度处理同样受益不均。SHL 的事后等距实验中，530 个卫星测试秒换为异源邻秒的 Wi-Fi，有 527 个的六列值完全相同。使用发布尺度的卫星表示时，Wi-Fi 对两种训练条件的分类帮助分别为 32.62、28.95 点，固定模型替换邻秒 Wi-Fi 均零改判。[姿态实验](fixed_posture_20261203/README.md) · [SHL 对照](shl_natural_context_20261203/README.md) |
| 不同验证方式选出的处理，在新录制上差多少？ | ExtraSensory 的同人同活动第三段留出采用整段音频。50 人、831 段、2,493 个外层窗，另段验证比同段验证选出的处理高 2.12 点，比固定统一 g 高 0.19 点。前者衡量整套验证安排的选择后果，不能全部归给固定模型的音频置换。[外层结果与区间](outer_record_choice_20261203/README.md) |

来源追踪、去均值和陀螺仪辅助核验保留为单位研究的实证基础。少标注反向动作有独立的标签任务和两处厨房对照。[来源与单位修复](../imu_validation_dec/README.md) · [相反动作研究](../inverse_review_20261202/crosscheck/README.md) · [早期单位研究框架](https://github.com/Sparkling-Flames/graduate-paper/blob/5fb32c4f0a755146ff0dedc12738dcefa375ed22/studies/imu_next/paper_outline_zh.md)
