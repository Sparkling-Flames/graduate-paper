# 课题设计子链与可复核数据
五个编号 Markdown 对应本地“课题构思与研究问题确定”的五份提示词，按实际展开与执行顺序保存。01 从 DAGHAR 精读提出时间尺度和标签覆盖两个方向；02 明确证伪条件；03 在逐人清点原始活动时发现错误候选；04 结合局部文献和全量复原确认原始来源；05 给出标准化前后、简单检测与分段滤波的反证。活动资料与论文见各记录。主线程的分类评估在同级 experiment 目录。
 
在项目根目录依次运行：
 
```powershell
D:\anaconda\python.exe -B studies/prompt_cycle_20261130/design/wisdm_clock.py
D:\anaconda\python.exe -B studies/prompt_cycle_20261130/design/duplicate_control.py
D:\anaconda\python.exe -B studies/prompt_cycle_20261130/design/filter_counterfactual.py
```
 
使用项目 data 中的 WISDM_507.zip、DAGHAR_standardized_v1.zip、DAGHAR_standardized_v2.zip、DAGHAR_baseline.zip。wisdm_window_clock.csv.gz 的每行包含发布划分、参与者、活动、实际匹配的原始活动、窗号、三轴插值误差、每路时钟回退数、原始起点、每窗的陀螺仪原始区间和覆盖该窗原始采样间隔的最大值。原始行号指该人该活动的子序列。连续时钟的 11,820 个窗口中只有 4 个覆盖大于 0.15 秒的原始采样间隔，全部在训练；另 476 窗属于有时钟回退的训练录制。不能把“该录制曾回退”理解成 476 个窗口各自跨越了回退处。
 
duplicate_scan.csv 为不输入用户、窗号或标签先分组、再检查标签冲突的全域对照；同源两视图分开报告。conflicting_windows.csv 列出每个冲突窗口对。filter_counterfactual.csv 给出从原始文件重建时与发布表的误差、以物理块边界重置滤波后的两个副本差，以及离边界的距离。关心实际错标可直接筛 source_activity 与 activity 不同的行。文件中的 A 为走、B 为跑、D 为坐、E 为站。
