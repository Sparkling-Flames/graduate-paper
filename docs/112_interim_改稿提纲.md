# JC4000 中期报告改稿提纲

**正式项目**　Knowledge Distillation for Lightweight Human Activity Recognition (#112)  
**建议英文拟题**　The Role of Clip-Specific Teacher Targets in Lightweight Video Fight Recognition  
**研究问题**　When a lightweight student receives its own clip’s teacher score rather than a score from another clip of the same class, does it better preserve the teacher’s within-class ranking? Does that change improve ROC-AUC or macro-F1 on held-out clips, including clips from another source?

这是供学生改稿和与导师讨论的方案。已知导师支持在既有思路上做可解释的改动。当前具体视频题目仍待商定。已有数据准备、训练和评分为 Codex 运行的先导；个人工作用将来时写明要复现、核对和解释什么。

## 按学校模板组织正文

| 英文栏目 | 建议写入报告的内容及证据 |
|---|---|
| Title and identification | 标题下列姓名、学号、专业、Aberdeen 邮箱和模板单位。保留正式项目名，具体拟题说明做何种蒸馏研究。 |
| Introduction | 部署时只运行小模型。硬标签告诉学生一段视频属于哪类，教师还可能给同类不同短片不同分数。问题在于这种逐片差异是否值得保留。用 UCI HAR、MotionSense 一句交代动机。引用经典 KD 文献及相关视频数据集论文。 |
| Goals | 核心一，复现 RLVS 上硬标签、直接标签平滑、正常配对 KD、同类交换 KD。核心二，区分教师排序传递、真实标签区分、默认决策分类。对冻结的 RLVS 模型用 OWF 检查跨来源边界，Hockey 用已有协议作场景对照。时间充裕时才考虑减少学生输入帧数。 |
| Methodology | RLVS 按已识别素材组划分，分别用原教师与视频预训练教师做正常和同类交换 KD。正常与交换共享真实标签、种子和预算，原片与翻转提示按同一供体交换。在开发折检查教师匹配输入后的纠错能力，另以固定轮次隔离温度变化。论文主比较仍用各自源验证选轮的模型。外测明确教师、训练温度及选轮规则，分别报告类内师生相关、真实标签 AUC 和默认 macro-F1。[复核依据](../experiments/video_kd_pilot/temperature_review/README.md) |
| Resources Required | 已有 Windows、RTX 4060 Laptop、共享 Python 3.11/PyTorch CUDA 环境、PyAV、三库短片清单、冻结权重及逐片预测。写清 RLVS 的 violence/non-violence 与 OWF、Hockey 的 fight/non-fight 标签。 |
| Risk Assessment | 来源和制作格式与标签混杂 → 逐库报告，辅以静态帧或格式对照。事件身份缺失 → 筛近重复、按编号分块，限定为短片与来源泛化。交换表和随机种子可能改变结果 → 保存供体表、逐种子差及条件性区间。时间不足 → 优先交付 RLVS 四组和 OWF 冻结外测，缩减 Hockey 扩展。 |
| Timetable | 使用下图和下面的依赖关系。进度条专指学生本人工作。模板内 2023 年日期为示例。 |
| References | 正文按论点引用 KD 原论文、数据集原论文或作者说明，以及实际用到的相关方法。用自己的 BibTeX 条目替换模板中的示例。 |

## 可用于 Introduction 末段的可行性证据

以下英文段落描述原教师、统一 15 轮和默认阈值。写教师替换时，应单独引用[RLVS 预训练教师的开发纠错与学生传递](../experiments/video_kd_pilot/pretrained_teacher/README.md)。这些先导均由 Codex 运行。

> In a grouped pilot on 209 held-out RLVS clips, matching each training clip to its own teacher score increased within-class teacher–student rank correlation by 0.133 over within-class reassignment. The macro-F1 difference was +0.87 percentage points (conditional 95% interval −1.52 to +2.86). On 563 OWF clips, the same frozen models showed a similar increase in rank correlation (+0.133), while macro-F1 fell by 7.04 points. I will reproduce these comparisons and examine when closer agreement with the teacher improves recognition.

上述数字来自 Codex 已运行的分组试验。复现时先按局部画面重叠、视觉分量与编号块归组，每折单独训练教师。RLVS 四种学生统一取第 15 轮，用本折训练片重估 BatchNorm。下段九格为纠错前的补充探索。[主结果及分母](../experiments/video_kd_pilot/grouped_v2/thesis_results.csv)

三种训练来源 × 三种测试来源的九格均值均显示正常配对提高师生类内排序相关，配平训练预算后方向相同。九格共享测试片段，后续 OWF 的 120 条是 563 条的子集。不要将其计为九次独立验证或另一批外测。四页内优先保留上面的同库与跨库对比，九格留给论文正文。[交换协议及结果](../experiments/video_kd_pilot/target_alignment/README.md) · [对照证据与限制](本科112_研究方向与对照证据.md)

## 个人任务、依赖与里程碑

![学生个人实验和写作甘特图](112_interim_gantt.png)

| 有效周 | 输入、依赖与阶段产物 |
|---|---|
| 1–2 | 核对标签、清单与实验归属，跟踪一条 RLVS 视频从输入到教师输出的过程。第 1 周动笔，完成动机与研究问题。 |
| 2–4 | 划分核对后，用同一学生种子跑通四种条件；给出配对示例、供体编号和第一张三指标表。这是可提前完成的最小项目。 |
| 4–6 | 单种子流程通过后，复现配对种子和交换表，按冻结的共同轮次保存学生权重。重算 RLVS 结果并写方法和同库结果。 |
| 6–8 | 用冻结权重评价 OWF，核对 563 与 120 的分母及重合；用 Hockey 解释同类排序、AUC 与 F1 可能分开。第 8 周交核心章节征求反馈。 |
| 8–10 | 从预测复算表格、核对等预算比较及引用，整合反馈，第 10 周完成整稿。 |
| 11–12 | 检查脚本、数据清单与引文，修改并整理可提交版本。 |

沿用原约定的 16 日起算、寒假暂停、12 个有效周。第 8、10、12 周是个人项目节点。课程要求先与导师商定，经 MyAberdeen 以 PDF 附件提交，正式截止日待查课程提交页面。建议排版为第 1 页题目、动机与目标，第 2 页方法与先导证据，第 3 页资源、风险与应对，第 4 页时间表与参考文献。整体最多 4 页 A4，使用指南指定的 11 pt 无衬线或 12 pt 衬线字体。

[课程指南](../interim%20report%20files/The%20Interim%20Report%20Guidelines.pdf) · [可编辑甘特图片段](112_interim_gantt.tex)（复制到学校 LaTeX 工程，与主文件同目录，以 `\input{112_interim_gantt}` 替换示例 figure）
