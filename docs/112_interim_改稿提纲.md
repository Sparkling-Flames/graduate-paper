# JC4000 中期报告改稿提纲

**正式项目**　Knowledge Distillation for Lightweight Human Activity Recognition (#112)  
**建议英文拟题**　The Role of Clip-Specific Teacher Targets in Lightweight Video Fight Recognition  
**研究问题**　How much does a lightweight video student gain when a teacher score matches the clip’s class, its confidence tier within that class, or the exact clip? Where do the gains in ranking and recognition appear on held-out videos?

这是供学生改稿和与导师讨论的方案。已知导师支持在既有思路上做可解释的改动。当前具体视频题目仍待商定。已有数据准备、训练和评分为 Codex 运行的先导；个人工作用将来时写明要复现、核对和解释什么。

## 按学校模板组织正文

| 英文栏目 | 建议写入报告的内容及证据 |
|---|---|
| Title and identification | 标题下列姓名、学号、专业、Aberdeen 邮箱和模板单位。保留正式项目名，具体拟题说明做何种蒸馏研究。 |
| Introduction | 部署时只运行小模型。教师会给同类短片不同分数，为何值得保留这种差别？用 UCI HAR 一句交代动机，引用视频难度自适应与同类换分先例，再说明增加置信档中间条件的理由。[文献与方法出处](../experiments/video_kd_pilot/confidence_tiers/transfer/README.md) |
| Goals | 复现 RLVS 的三种分配，测量保留档位及精确配对的两段收益。检查哪类片对排得更准，学生能否识别自己的错片。用 OWF 冻结外测、Hockey 补充对照。 |
| Methodology | 按素材分组，在每个 RLVS 训练折拟合视频预训练教师。比较三种分配时，固定学生、温度、种子、损失权重和第 30 轮，原片与翻转提示成对移动。报告真实标签 AUC、默认 macro-F1 和按素材组配对的差值。硬标签、标签平滑和各自选轮来自普通监督对照。把教师排对／排反的片对分析标明为事后诊断。[主实验协议](../experiments/video_kd_pilot/confidence_tiers/protocol.md) |
| Resources Required | 已有 Windows、RTX 4060 Laptop、共享 Python 3.11/PyTorch CUDA 环境、PyAV、三库短片清单、冻结权重及逐片预测。写清 RLVS 的 violence/non-violence 与 OWF、Hockey 的 fight/non-fight 标签。 |
| Risk Assessment | 素材身份和来源混杂。将已识别的关联短片整组隔离，逐库报告，说明同一事件的身份难以核实。保留供体表及逐种子差。优先复现 RLVS 三种分配和 OWF 冻结外测。 |
| Timetable | 使用下图和下面的依赖关系。进度条专指学生本人工作。模板内 2023 年日期为示例。 |
| References | 正文按论点引用 KD 原论文、数据集原论文或作者说明，以及实际用到的相关方法。用自己的 BibTeX 条目替换模板中的示例。 |

## 可用于 Introduction 末段的可行性证据

以下数字来自 Codex 完成的先导实验。学生可以据此交代可行性，用将来时陈述亲自复现的工作。

> A grouped pilot on 924 RLVS development clips compared three assignments of the same teacher scores. Mean ROC-AUC was 0.8543 when scores were shuffled within class, 0.8647 when the shuffle preserved each clip’s confidence tier, and 0.8777 when clips received their own scores. I will reproduce this comparison and examine which violent and nonviolent clips change order, including pairs the teacher ranks incorrectly.

三种分配共享折、种子和训练片重估的 BatchNorm。开发集每条片只由留出其素材组的折评价。关键消融保留教师档位，改由硬标签学生给档内片排序。开发 AUC 为 0.8661，精确配对在四个折上均高于它。[训练与评分数据](../experiments/video_kd_pilot/confidence_tiers/README.md) · [档内难度消融](../experiments/video_kd_pilot/confidence_tiers/student_order/README.md)

## 个人任务、依赖与里程碑

![学生个人实验和写作甘特图](112_interim_gantt.png)

| 有效周 | 输入、依赖与阶段产物 |
|---|---|
| 1–2 | 核对标签、清单与实验归属，跟踪一条 RLVS 视频从输入到教师输出的过程。第 1 周动笔，完成动机与研究问题。 |
| 2–4 | 划分核对后，用同一学生种子跑通硬标签和三种分配。给出配对示例、供体编号和第一张结果表。 |
| 4–6 | 单种子流程通过后，复现配对种子和交换表，按冻结的共同轮次保存学生权重。重算 RLVS 结果并写方法和同库结果。 |
| 6–8 | 用冻结权重评价 OWF，核对 563 与 120 的分母及重合；用 Hockey 解释同类排序、AUC 与 F1 可能分开。第 8 周交核心章节征求反馈。 |
| 8–10 | 从预测复算表格、核对等预算比较及引用，整合反馈，第 10 周完成整稿。 |
| 11–12 | 检查脚本、数据清单与引文，修改并整理可提交版本。 |

沿用原约定的 16 日起算、寒假暂停、12 个有效周。第 8、10、12 周是个人项目节点。课程要求先与导师商定，经 MyAberdeen 以 PDF 附件提交，正式截止日待查课程提交页面。建议排版为第 1 页题目、动机与目标，第 2 页方法与先导证据，第 3 页资源、风险与应对，第 4 页时间表与参考文献。整体最多 4 页 A4，使用指南指定的 11 pt 无衬线或 12 pt 衬线字体。

[课程指南](../interim%20report%20files/The%20Interim%20Report%20Guidelines.pdf) · [可编辑甘特图片段](112_interim_gantt.tex)（复制到学校 LaTeX 工程，与主文件同目录，以 `\input{112_interim_gantt}` 替换示例 figure）
