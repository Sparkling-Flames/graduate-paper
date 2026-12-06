# 本科112：冻结学生32维特征后，重拟合线性头能恢复多少误报？

## 结论

**本次重拟合没有解决关注的持续误报，也不足以替换原 C=1 学生作为主参照。** 固定原 C=1 的12个第30轮学生，冻结卷积和 BatchNorm，仅重拟合32维线性头后，开发 macro-F1 从75.85%变为76.37%，差为 **+0.52点，95%素材组条件区间[−1.20,+2.12]**；AUC几乎不变，NLL从0.5918升到0.7953，高置信错误从178次升到256次。49条旧持续误报中，只有同一条 `NV_597` 在两个种子下被纠正；七条小提琴片的21次判断仍全部错误。

这项结果支持收紧解释：在本次真实标签、正则选择和固定表示下，另一个线性读出能改变少量折外判断，但没有获得稳定的总体分类收益，也没有修复主要持续误报。它不能证明32维特征不含相关信息，不能证明八帧不够，更不能仅凭这项结果决定增加学生容量。

![C1 frozen head diagnostic](figures/c1_head_diagnostic.png)

## 1. 来源、主线与复核范围

本实验保持本科线的 **19,258参数学生**，输入8帧64×64，使用四个既有素材折和种子20261121、20261122、20261123。主来源是原教师C=1蒸馏的12个学生；CE、训练时缩放C1、真实C0.1的36个学生只作完整平行描述，未从中挑最好来源替换主线。

源权重固定为[PR #2提交 fdeb73d](https://github.com/Sparkling-Flames/graduate-paper/tree/fdeb73d95aae5043539f9df325487957af843e17/experiments/video_kd_pilot/teacher_scale_control/fits)的 `best.pt`。这些文件是固定第30轮、已用对应训练片更新BN统计的归档权重；本轮保持它们的BN状态。用户随后推送的[abb152b](https://github.com/Sparkling-Flames/graduate-paper/tree/abb152bc963e3c2487293a584447a06039ae9527/experiments/video_kd_pilot/teacher_scale_review)新增内部留出复核和人工审片记录，没有改变本次48个源权重或源训练代码。

本轮模型处理只覆盖924条开发片、80素材组，包含340条非暴力片和584条暴力片。每个读出条件覆盖924条不同片的三个种子，即2,772次重复判断。F1、AUC、NLL先逐外折计算，再等权平均四折和三个种子；错误事件按三个种子合计。**不把2,772次判断称为2,772条独立视频。** AUC使用每个模型的margin，未合并不同模型的分数另算主AUC。

另从用户已经保存的旧留出预测独立复算了其报告：全924片重训后，训练时缩放相对C1在209片留出上纠正2次误报、引入14次，纠正16次漏判、引入17次，三种子平均F1差−2.65点[−6.18,+0.60]；推理时缩放保持627次判决，NLL 0.3920→0.3534、高置信错误20→4。后者NLL差的条件区间仍跨零。详细来源和脚本范围见[本地更新独立复核](local_update_review.md)。**新头没有计算209片留出或外库的新预测，旧留出也已在项目中反复用于研究，不能再描述为从未查看的最终测试。**

## 2. 三个读出及训练协议

协议在实际头拟合前写定，见[protocol.md](protocol.md)及[设计审查](design_review.md)。模型前向保持仓库原 `Model(8)`，从原head的输入位置取得全局平均池化后的32维向量。训练片保存原图及水平翻转特征，验证片只计算原图。

| 读出 | 拟合对象 | 用途 |
|---|---|---|
| original | 原头，不拟合 | 原学生参照 |
| margin_affine | 原margin的 `a*m+b`，`a>0` | 检验仅调整原分数尺度和统一阈值能做到什么 |
| linear32 | 冻结32维上的 `wᵀh+b` | 检验重新组合既有特征是否有额外收益 |

两个新头都仅使用该外折训练片的真实标签，原图和翻转各权重0.5。标准化只拟合相应训练视图，截距不惩罚，不增加类别权重。目标为平均加权二元NLL加 `lambda_l2/2 * ||beta||²`；候选正则固定为 `[1e-4,1e-3,1e-2,0.1,1]`。每个外折训练集内使用三个素材折，以内层原图NLL的等折平均选正则；相同外折的所有来源/种子使用同一套实际内层成员。选定后用全部外折训练视图重拟合，外折验证不参与标准化、头拟合或选择。SciPy凸优化、解析梯度及KKT检查避免把明显未收敛的拟合当作负结果。

这里的一维头是**使用训练标签拟合的分数映射**，不能等同于在独立校准集拟合温度。它允许移动分类阈值，并不限于把分数变软。其正斜率保证每个外折内排序与AUC保持；32维新头可以改变排序。两者都将标准化折叠回原 `Linear(32,2)`，直接保存可加载的原结构 `.pt`，参数量仍是19,258。

内层CV存在必须说明的限制：冻结CNN此前已经见过全部外折训练标签，因此也见过内层验证片的标签。这里选择的是**既有表示上的头参数**，不是重新训练CNN的完整嵌套验证。外层评价仍未用这些外层片训练模型，但内层成绩不能作为完整流程泛化成绩。正则由NLL选择，也不等于对F1或误报率穷尽搜索。

## 3. 全部折外片：误报减少，漏判增加，概率评分变差

| C1读出 | macro-F1 | AUC | NLL↓ | 非暴力误报 | 暴力漏判 | 高置信错误 / 高置信预测 |
|---|---:|---:|---:|---:|---:|---:|
| 原头 | 75.8463% | 0.861099 | 0.591845 | 354 | 233 | 178 / 1,585 |
| 一维正仿射 | 76.0437% | 0.861099 | 0.711392 | 337 | 245 | 236 / 1,860 |
| 32维线性头 | 76.3689% | 0.860773 | 0.795279 | 326 | 248 | 256 / 1,942 |

高置信的定义为预测类别概率≥0.95，即 `abs(margin)>=log(19)`。NLL和高置信错误分别报告，NLL不能被单独解释为纯校准误差。

| 当前−参照 | F1差，点 [95%条件区间] | NLL差 [95%条件区间] | 误报纠正 / 新增 | 漏判纠正 / 新增 | 净多判对 |
|---|---:|---:|---:|---:|---:|
| 32维−原头 | +0.52 [−1.20,+2.12] | +0.2034 [+0.1297,+0.2785] | 52 / 24 | 25 / 40 | 13 |
| 一维−原头 | +0.20 [−0.44,+0.78] | +0.1195 [+0.0820,+0.1564] | 24 / 7 | 4 / 16 | 5 |
| 32维−一维 | +0.33 [−1.29,+1.91] | +0.0839 [+0.0378,+0.1322] | 41 / 30 | 33 / 36 | 8 |

32维相对原头的AUC差为−0.000326 [−0.009208,+0.009392]。三个种子的F1差依次为 **−0.35、+1.49、+0.43点**；NLL差依次为+0.1705、+0.1316、+0.3083。小幅平均F1上升没有显示可靠的跨组净优势，区间跨零也不代表两个头等效。

区间使用原外折内素材组配对bootstrap。2,000次预抽中1,995次同时保有各折两类，所有指标统一使用这些有效重抽；同组全部片、所有种子和读出共享组重数。区间固定CNN、拟合后的头和已选正则，不包含重新训练CNN、重新拟合头、重新选择正则或种子总体的不确定性。见[正式配对统计](analysis/README.md)、[逐种子差异](analysis/differences_by_seed.csv)、[区间](analysis/paired_group_intervals.csv)与[完整逐片改判](analysis/paired_clips.csv.gz)。

32维新头的12套判决都不能由原margin上的任意单一阈值完全复现，说明它确实改变了读取方向与排序关系；但这个事实不等于变化有益。AUC几乎不变、32维相对一维的F1区间跨零，限制了“新方向提供稳定额外收益”的解释。[排序与阈值核对](analysis/rank_and_threshold_by_fold_seed.csv)

## 4. 49条持续误报与小提琴素材组

49条持续误报来自16个素材组。重新联表确认原教师正确31条，同输入教师单独正确25条，两者共同正确19条；**19是交集，不是同输入教师的全部正确数**。人工内容记录来自用户的 `teacher_scale_review/nonviolent_content.csv`，不是本次模型根据类别名称推断的标注。

| 事先确定的观察子集 | 不同短片 | 三种子判断 | 32维新头纠正 | 一维新头纠正 |
|---|---:|---:|---:|---:|
| 全部持续误报 | 49 | 147 | 2 | 0 |
| 原教师正确 | 31 | 93 | 2 | 0 |
| 两教师共同正确 | 19 | 57 | 2 | 0 |
| 第30组小提琴 `NV_730–736` | 7 | 21 | 0 | 0 |

两次纠正均来自 **`NV_597`（第20组）**，对应种子20261121和20261123；中间种子仍误报。原margin分别从0.719804、1.292159变为−1.645981、−1.122084。用户人工记录将其描述为弦乐演奏者和指挥近景。其余48条片三个种子下全部仍错，没有一条在三个种子下都获得恢复。[49片完整结果](analysis/focus49_predictions.csv.gz) · [唯一纠正片与种子](analysis/focus49_corrected_judgments.csv)

第30组总共20条非暴力片。原四训练条件、全部三种子均判对的10条为 `NV_721–729` 及 `NV_740`，两类新头在C1上保留其30次正确判断。原来全错的是七条小提琴片及 `NV_739`；`NV_737/738` 原来有混合判决。32维头在该组对 `NV_738` 一次纠正、另一次新增，整组净变化为零。七条连续片只有一个素材组，不能当成七次独立验证。[第30组全部预测](analysis/group30_all_predictions.csv.gz)

49片外，32维新头纠正50次误报、引入24次，暴力漏判纠正25次、引入40次。因此总计13次净纠正中，只有2次来自这49条重点错误。全80组中，26组净改善、20组净变差、34组净零；最大净收益为第20组+8，最大净损失为第109组−13。后者全部是新增暴力漏判。这些计数解释收益与代价落在哪里，不是对F1作可加分解。[组贡献](analysis/primary_group_contributions.csv) · [子集得失](analysis/subset_paired_events_by_seed.csv)

## 5. 为什么训练拟合更好，却不能修复外折错误？

同样以真实标签NLL计算，C1原头在外折训练原图/翻转上的平均NLL为0.1101；一维新头为0.1009，32维为0.0759。两种新头均在 **12/12个模型上降低训练NLL，却在各自外折验证片上提高NLL**。一维头最终斜率全部大于1，范围1.0996–1.6693，扩大了原margin的概率映射斜率；截距同时移动边界，因此不意味着每条片的置信度都增加。32维和一维头的平均内层NLL分别为0.0926、0.1063，远低于对应外层结果。训练NLL使用原图及翻转，内层与外层NLL只使用原图，三者也来自不同样本，不能把差距全部归为单一机制。

这说明本次训练拟合增强未转化为外折概率质量改善。原头来自CE与KD共同训练，新头使用纯硬标签和不同的正则、优化程序；换头同时改变这些因素。因此既不能把结果全归因于“32维表示没有信息”，也不能只说“原头没收敛”。内层表示已经见过标签会限制内层成绩的含义，但目前没有单独隔离它对结果的贡献。[独立解释审查](interpretation_review.md)

同八帧教师判对，只能说明另一个模型能利用这些输入得到正确答案；不能推出当前学生的32维向量一定保留相同线索。本次线性探针正是在检查这种可读性。对七条小提琴，现有结果不支持“仅把最后线性头重新拟合就可恢复”的假设；对 `NV_597` 的局部成功也不能泛化为已经学会区分乐器演奏。

## 6. 对本科论文及后续实验的决定

1. **继续保留原C1为主参照。** 本次新头作为诊断结果报告，不升级为改进模型；同类交换主对照继续承担“每片自己的教师提示是否有价值”的问题。
2. **把三种问题分别写清楚。** 推理时缩小学生margin能保留全部判决，同时改变概率评分，本项目中观察到NLL点估计下降；训练时缩放教师分数可以改变重新训练后的误报/漏判取舍；冻结表示上的线性读出也会改变判决。三者都不自动带来稳定的分类提升。
3. **本次换头未证实能修复持续误报。** 本轮已完成预定的冻结头矩阵；其负结果不足以排除其他线性读出，也不能单独确定错误来自表示还是最终头。后续如需进一步定位，最小的新问题是固定同一表示，对比“保留原KD目标的头重拟合”与“纯硬标签头重拟合”，以区分目标改变的影响。它仍需事前锁定目标、正则选择与评价规则，属于待检验假设，不承诺解决误报。不能拿本轮外折结果回头选择更好的正则、阈值或小提琴特例。

这部分适合形成“诊断与局限”章节：保留有价值的反例和失败对照，限制因果解释。无需将本科主线改为更大模型或额外架构搜索。

## 7. 实现与独立核验

所有48个原学生的11,088个折外判决均复现；96个新头的22,176个判决也通过仓库原模型、原像素的独立回放。每个新权重的全部非head参数及BN缓冲区与源权重逐元素相同，所有模型仍为19,258参数。像素回放对保存部署margin的最大差为3.56×10⁻¹⁵；对保存主概率的最大差为1.54×10⁻⁷，一维主分析使用严格float64正仿射式，数值折叠差单独记录。全部判决一致。

1,440次内层拟合和96次最终拟合均通过收敛检查。独立从保存的训练特征、标准化和系数重算最终梯度，最大投影梯度为6.40×10⁻⁸。96次正则选择和训练标准化均核对通过。924条像素哈希与上一轮完全相同，缓存其余1,076行保持零。[像素与系数独立核验](audit/completion.json) · [96权重逐项核对](audit/checkpoint_audit.csv) · [优化核对](heads/optimization_audit.json)

完整交付包括48套冻结特征、96个原结构新头、实际内层成员、全部候选分数和逐片预测。像素缓存及原视频不重复提交。元数据内绝对路径记录原始运行环境；复现脚本接受显式仓库、输入、输出路径。

## 8. 复现

环境记录为Python3.12、CPU PyTorch2.7.1、NumPy2.3.5、SciPy1.17.0、scikit-learn1.8.0、PyAV16.1.0。实际内层分组已经保存；跨sklearn版本仅复用随机种子不能保证得到相同组号。

在仓库根目录，已有归档特征即可重新拟合并统计，不需要下载视频。建议写入新目录，不覆盖归档结果：

```bash
python -m pip install -r experiments/video_kd_pilot/frozen_student_head/requirements.txt
python experiments/video_kd_pilot/frozen_student_head/fit_heads.py --repo . --features-root experiments/video_kd_pilot/frozen_student_head/features --output /tmp/head_replay/heads --threads 1
python experiments/video_kd_pilot/frozen_student_head/analyze_heads.py --repo . --heads /tmp/head_replay/heads --output /tmp/head_replay/analysis --bootstrap-draws 2000 --bootstrap-seed 1121206 --violin-clips rlvs/NV_730.mp4 rlvs/NV_731.mp4 rlvs/NV_732.mp4 rlvs/NV_733.mp4 rlvs/NV_734.mp4 rlvs/NV_735.mp4 rlvs/NV_736.mp4
```

若要从像素重建并回放归档96个头，先重建仅开发片的缓存，再核对哈希；`audit_head_pixels.py` 的 `--root` 指向本实验根目录，像素路径可以位于独立临时目录：

```bash
python experiments/video_kd_pilot/cloud_followup_20261206/rebuild_development_pixels.py --repo . --output /tmp/head_pixels --workers 5
python experiments/video_kd_pilot/frozen_student_head/verify_pixels.py --repo . --data /tmp/head_pixels
python experiments/video_kd_pilot/frozen_student_head/audit_head_pixels.py --repo . --root experiments/video_kd_pilot/frozen_student_head --pixels /tmp/head_pixels/rlvs_development_rgb.npy --threads 4
```

要独立重提特征，可运行：

```bash
python experiments/video_kd_pilot/frozen_student_head/extract_features.py --repo . --pixels /tmp/head_pixels/rlvs_development_rgb.npy --output /tmp/head_replay/features --threads 4
```

若使用这些重提特征拟合，将前述拟合命令的 `--features-root` 改为 `/tmp/head_replay/features`，并另设新的输出目录。对已经完成的 `/tmp/head_replay/analysis` 绘图：

```bash
python experiments/video_kd_pilot/frozen_student_head/make_figure.py --root /tmp/head_replay
```

源权重、特征、拟合源码及审计源码的SHA均保存；`artifact_manifest.csv`记录本交付文件内容的SHA-256和Git blob SHA。

## 9. 原始文献及可下载PDF

方法依据是独立线性探针和表示/分类器分离，而不是预设“换头必然改善”。Alain与Bengio将线性可读性与信息量区分；Kang等的cRT冻结表示后训练分类器，但其长尾、多类别、类别均衡设置不能直接移植成对本项目错误原因的结论。[文献与适用边界](literature_note.md)

1. **Guillaume Alain, Yoshua Bengio. 2017. _Understanding Intermediate Layers Using Linear Classifier Probes_. 5th International Conference on Learning Representations (ICLR), Workshop Track Proceedings.** [会议官方PDF](https://openreview.net/pdf?id=HJ4-rAVtl)。本文对可读性及验证表现的讨论亦参照其2018年扩展版：[arXiv:1610.01644v4 PDF](https://arxiv.org/pdf/1610.01644v4)。不将扩展版误标为2017主会论文。
2. **Bingyi Kang, Saining Xie, Marcus Rohrbach, Zhicheng Yan, Albert Gordo, Jiashi Feng, Yannis Kalantidis. 2020. _Decoupling Representation and Classifier for Long-Tailed Recognition_. International Conference on Learning Representations (ICLR).** [会议官方PDF](https://openreview.net/pdf?id=r1gRTCVFvB)；[作者预印本PDF](https://arxiv.org/pdf/1910.09217v2)。
