# 连续人体活动识别中，提频为何改变事件确认率？

[Auto Research 研究汇总报告](Auto_Research_研究汇总报告.docx) · [运行前方案及第二轮追加方案](protocol.md) · [提示词逐项执行记录](提示词执行记录.md)

按人评价三个公开数据集。对相同预测，每五个更新点检查一次、要求连续三票（A），与逐点检查、要求最近三票都正确（D）相比，主模型在 OPPORTUNITY、HAPT、Daphnet 的事件确认率分别提高 15.60、15.00、20.84 个百分点。把逐点检查改为首末间全部 11 个位置一致（C），相对 A 的变化分别为 +2.06、+2.96、−2.36 个百分点。OPPORTUNITY 的另一蒸馏学生分别为 +20.72 和 +3.83。HAPT 与 Daphnet 各自独立训练模型。

## 四种对照与估计目标

| 规则 | 多久尝试一次 | 确认时读取哪些时刻的硬分类（以基础步为单位） |
|---|---|---|
| A | 每 5 步，平均五个记录起点 | t、t−5、t−10 |
| B | 每步 | t、t−5、t−10 |
| C | 每步 | t、t−1、…、t−10 |
| D | 每步 | t、t−1、t−2 |

OPPORTUNITY 和 HAPT 一步约 100 ms，Daphnet 一步为 93.75 ms。A 与 C 的首末证据间隔相同，C 额外检查八个中间位置。事件主指标要求所有参与确认的证据位于动作开始后至标注结束或五秒之内。一个事件在不同起点的结果先平均，再汇总事件。另表从完整连续记录上产生通知，届时模型并不知道动作起止；该表允许用到边界前证据，判定通知是否落在目标片段内。

对同一事件和相位，令正确票的时刻序号为 i₁,…,iₕ。若 h≥3，最少夹杂错误票数为 minⱼ(iⱼ₊₂−iⱼ−2)。值为 0 即有连续三票，值 ≤b 即至少有三张正确票出现在 3+b 个决策位置内。只要冻结时钟、预测、截止时间且要求至少三张事件内正确硬票，当前漏检中能通过放宽票距补回的比例上限，就是“已有三票但被中断”的事件比例。本上限不适用于概率重加权、降低票数要求或使用边界前证据。

## 输入与复跑

从仓库根目录运行。OPPORTUNITY 使用仓库 11 月 27 日快照（S1–S3 的原始信号缓存、事件表、归一化器和折外模型末轮权重）。HAPT 和 Daphnet 分别存为 `data/HAPT_source.zip`、`data/Daphnet.zip`，脚本直接读原始 ZIP。公开数据的来源为 [OPPORTUNITY](https://doi.org/10.24432/C5M027)、[HAPT 官方下载](https://archive.ics.uci.edu/static/public/341/smartphone%2Bbased%2Brecognition%2Bof%2Bhuman%2Bactivities%2Band%2Bpostural%2Btransitions.zip)、[Daphnet 官方下载](https://archive.ics.uci.edu/static/public/245/daphnet%2Bfreezing%2Bof%2Bgait.zip)。

```powershell
python -B experiments/confirmation_limits/run.py
python -B experiments/confirmation_limits/compare.py
python -B experiments/confirmation_limits/stress.py
```

训练与推理使用 Python 3.12.1、NumPy 2.4.0、pandas 2.3.3、scikit-learn 1.8.0、PyTorch 2.10.0 CPU；制图另需 Matplotlib。随机森林固定种子 117。HAPT 用全部官方训练人员训练，保留完整尾随原始信号，监督只取有标签的末端；九个测试人员的标签只用于评分。Daphnet 每折训练九人，以余下一人的连续记录评分，不把同一个人的不同记录拆到训练和验证两侧。Daphnet 上没有冻结事件的两人仍贡献背景。两种随机森林用于检验不同预测流上的评价结果，均为固定基线。

## 核查入口

- [逐事件相位结果](results/event_phases.csv.gz)保留原始事件标识、可用输出数、正确数、最少夹错数和期限内结果。[主结果](results/summary.csv)、[按人](results/by_person.csv)与[按动作](results/by_class.csv)使用同一分母定义。
- [四规则逐事件](results/clock_events.csv.gz)与[四规则汇总](results/clock_summary.csv)可复核每一项差值。[按人敏感性](results/participant_sensitivity.csv)给出人员等权结果、符号和人员重抽样区间。重抽样时模型固定，未计入重训方差，人数仅三人的库只列范围。
- [错误起点与错误时点](results/clock_burden_summary.csv)分别度量确认状态从无到有或换类时标签错误的次数、已标注有效输出中被错类确认的比例。A 的原始次数和暴露时长均汇总了五个部署起点，只把两者的比值作为每小时负担。各库评价的目标类不同，绝对报警负担不宜跨库直接比较。
- [冷却时间与真实通知](results/notification_summary.csv)提供记录级实时通知的事件覆盖和每小时错误通知。每类在发出通知后分别冷却 0、1 或 3 秒。已经在事件开始前触发、随后持续保持的状态不再重复发通知。此处“错误”依照通知时刻标签，未设置边界容忍带。
- [Daphnet 阈值敏感性](results/threshold_sensitivity.csv)在相同折外概率上固定用 0.25、0.50、0.75 产生标签。阈值 0.25 时同跨度 C−A 变为 +1.18 个百分点；0.50 时的负差是特定工作点的描述。三种阈值均按原样报告。

代码检查了原库 1,610 个模型–事件判决与历史表逐项一致，所有事件的 3、4、5 点确认与另一份滚动计数实现一致，B 的事件命中等于所有 A 起点的并集，且 C 同时是 B、D 的子集。HAPT 的官方测试人员现已用于此研究；后续根据其结果设计的改动需要独立证据。
