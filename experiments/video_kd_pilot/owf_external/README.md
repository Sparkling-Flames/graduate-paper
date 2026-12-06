# 本科 #112 · 冻结视频模型在 OWF 上的表现

建议深入分析 RLVS 子集和 OWF。前者已有同库留出结果，后者提供全新的测试来源，可以用同一批冻结权重回答“源教师在新来源上保留的识别能力，有多少也出现在蒸馏学生上”。Hockey 保留为已有场景对照。当前标准输出蒸馏在这两条外测路径上都没有达到预先约定的推进条件。

## 实际样本和模型

作者发布的 600 条 TikTok 短片全部解码。和先导的 1,000 条 Hockey、1,328 条 RLVS 一起检查视觉近重复。按既定规则，OWF 内记录 47 对相似片段，排除标签冲突分量中的 6 条和同标签近重复组中的 31 条，未检出连接到两个源库的分量。最终 563 条用于外测，其中 fighting 297 条、no_fight 266 条。没有目标训练或验证环节。筛查只能覆盖设定阈值下的相似性，事件、原视频、人员独立性未知。

Hockey 源训练/验证/测试为 674/156/157，RLVS 子集为 919/193/186。使用每库的教师及 CE、LS、KD 三组学生的原 best.pt，权重和选轮均与原训练一致。教师 161,450 个参数，学生 19,258 个。以下教师各一个种子，学生先逐种子计算两类 macro-F1 再平均。

| 训练源 → OWF | 教师 % | CE % | LS % | KD % | 教师−LS（点） | KD−LS（点） | KD−CE（点） |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hockey | 51.07 | 48.54 | 49.47 | 49.75 | +1.60 | +0.28 | +1.21 |
| RLVS 子集 | 56.66 | 48.47 | 47.31 | 46.04 | +9.35 | −1.27 | −2.43 |

Hockey 的 KD−LS 在三个配对种子上依次为 −0.65、+4.25、−2.75 点；RLVS 为 −2.45、+2.74、−4.11 点。按类内十个连续编号为一块，配对重采样 2,000 次，均值差的 95% 条件区间分别为 [−2.58, +2.89] 和 [−3.64, +1.23] 点。教师−LS 的对应区间分别为 [−4.15, +6.92] 和 [+4.29, +14.70] 点。后者是固定一个教师、三个学生和一个外测库下的比较，不能量化重训教师的不确定性。

## 学生在哪些短片上改变判断

每个来源有 563 × 3 = 1,689 个短片与种子组合。Hockey 的 KD 相对 LS 纠正 96 次、新增 90 次错误。在 no_fight 类净增 60 次正确，在 fighting 类净减 54 次正确。RLVS 的 KD 纠正 112 次、新增 128 次错误，两类分别净减 12 和 4 次正确。重复种子上的同一视频会再次计数。

RLVS 教师虽然高于三名 LS 学生，在 OWF 上仍只检出 103/297 条 fighting（34.68%），同时判对 228/266 条 no_fight（85.71%）。这限定了“教师较强”的实际含义。现有数据支持分析源变化、类别召回与学生种子差异；无法据此归因于平台、拍摄方式、容量或损失函数中的某一个因素。OWF 已经开封，后续用它选择方法会改变它的验证角色。

## 五个候选的筛选

- RLVS 保留为训练来源。先导使用固定的 664+664 条文件，采集属性与标签有关，且外测中教师与学生出现可量化的差距。[数据集](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)
- OWF 保留为外部目标。标签可直接映射到打架与非打架，首次外测全部学生均已纳入。[作者发布页](https://github.com/ResearchPaperCodes/AMP-OWF)
- Hockey 保留为已完成对照。标签平滑学生在同库为 94.90%，在 OWF 为 49.47%。[数据集](https://www.kaggle.com/datasets/yassershrief/hockey-fight-vidoes)
- RWF-2000 暂缓。作者因隐私原因停止在项目网站提供视频，本轮没有核实到作者授权的替代下载渠道。[作者说明](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
- XD-Violence 暂缓。它包含 4,754 段未裁剪视频、217 小时和多种事件类别；若使用，需另定义时序标注与定位指标或整段弱监督任务。当前八帧短片指标不能直接衡量其时序定位能力。[作者说明](https://roc-ng.github.io/XD-Violence/)

## 复现与逐片证据

从作者 OWF 下载链接取得 ZIP，保存为项目内 `data/video_har/owf.zip`。保留原先的两个 RGB 缓存、先导清单、训练曲线、完成记录与 best.pt。在仓库根目录运行：

```powershell
D:/Envs/pytorch-gpu/Scripts/python.exe experiments/video_kd_pilot/owf_external/run.py
```

[评分前协议](protocol.md) · [全部 600 条及纳入状态](manifest.csv) · [相似对](similar_pairs.csv) · [20 个权重路径、轮次和混淆矩阵](scores.csv) · [11,260 条逐片预测与概率](predictions.csv) · [配对差与区间](contrasts.csv) · [逐片配对得失](paired_changes.csv) · [源划分总清单](../results/manifest.csv) · [Hockey 训练和验证成员](../results/hockey/training_membership.json) · [RLVS 训练和验证成员](../results/rlvs/training_membership.json)
