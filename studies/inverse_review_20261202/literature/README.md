# 相反动作生成：独立文献与物理审查

日期：2026-12-02。审查对象：`7f04fca` 的 `studies/journal_discovery_20261202`。本文件区分已发表工作、数学推导和待验证假设；没有将文献检索未命中解释为不存在先例。

## 判断

值得继续做有期限的验证，但不能以“首次把开倒放成关”“首次发现倒放会改标签”“首次自动挑选适合增强的动作”为创新点。这些表述分别被 Retro-Actions、AutoAugHAR、MADA 等覆盖。可争取的贡献是一个更具体的决策问题：**真实反向标签很少时，依据可观测的传感器信息，何时应合成反向动作，何时直接使用少量真实模板更划算？**

跨域迁移不因存在源方法而失去价值。这里确有传感器特有问题：加速度与角速度在时间反演下的奇偶性不同；真实人类动作不必是同一运动轨迹的逆过程；腕部测量还取决于姿态、握持和回程阶段。因此，贡献必须落实为能跨动作或采集条件验证的判断规则与同标注预算收益，不能只有一个修正变换和成功、失败案例表。

**结合本轮新增表示对照后的更新：继续推进的理由增强，但应改变原叙事。** [UTD 新结果](../utd/summary.csv) 中，完整相位波形的失败可以由同一数据上的低维均值表示大幅修复。因此，不应再把原分类器的 0/32 当作“这种动作不能生成”的证据。更合适的问题是：**在给定物体与佩戴条件下，什么表示能保留可转移的方向信息，以及何时值得用反向合成代替真实标注？** “表示影响泛化”本身也是一般知识；本项目的贡献仍需由具体可解释的失配、固定标注预算和独立验证支撑。

## 最接近的原始研究

### 1. Retro-Actions 已有标签互换、自动发现及无目标类真样本训练

**Will Price and Dima Damen. 2019. “Retro-Actions: Learning ‘Close’ by Time-Reversing ‘Open’ Videos.” Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW).**

- [正式官方 PDF](https://openaccess.thecvf.com/content_ICCVW_2019/papers/MDALC/Price_Retro-Actions_Learning_Close_by_Time-Reversing_Open_Videos_ICCVW_2019_paper.pdf)
- [作者所在大学记录](https://research-information.bris.ac.uk/en/publications/retro-actions-learning-close-by-time-reversing-open-videos/)

已核对正文 §3–5 的方法与实验。§3 定义保持标签、互换标签和产生新类别的变换；§3.1 从已训练分类器对变换样本的反应中自动发现类别映射，使用双向 affinity；§3.2 直接训练合成的目标动作并在真实目标动作上测试。§4 同时人工审核类别语义与倒放视频，开展知觉检验；§5.1 使用人工映射评价自动发现，§5.4 再使用发现的映射训练。其自动发现不等于“只有两条反向数据便可可靠决定是否值得合成”：发现阶段利用已有模型和类别监督，阈值也通过映射真值评价。因此少标注预算决策仍存在研究空间，但必须明确与该文的差别。

该文已经讨论 Jester 顺逆转手的左右手偏好，以及动作中的非对称冲量。这进一步说明“反义词→倒放标签”的语义映射不能代替动作验证。

### 2. MODA 已有物理一致性与少样本 IMU 增强

**Yinghao Wu, Shihui Guo, and Yipeng Qin. 2025. “MODA: Motion-Drift Augmentation for Inertial Human Motion Analysis.” Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 27771–27781.**

- [正式官方 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_MODA_Motion-Drift_Augmentation_for_Inertial_Human_Motion_Analysis_CVPR_2025_paper.pdf)
- [官方补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wu_MODA_Motion-Drift_Augmentation_CVPR_2025_supplemental.pdf)
- [官方出版记录](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_MODA_Motion-Drift_Augmentation_for_Inertial_Human_Motion_Analysis_CVPR_2025_paper.html)

已读主文和补充。§3 分析多模态和运动一致性，§4 用传感器相对身体滑移及转动生成数据；实验包括 few-shot。特别要避免误引：本文主要建模的转动输入是姿态矩阵 `R(t)`，不是本项目的原始角速度 `ω(t)`。补充的 flipping 包含一种倒序和三种随机置换。主文对 flipping 的笼统批评不能当作“加速度倒放且角速度变号也必然无效”的证明；本文也未解决相反标签互换的低预算决策。

### 3. AutoAugHAR 已有 IMU 增强策略自动选择

**Yexu Zhou, Haibin Zhao, Yiran Huang, Tobias Röddiger, Murat Kurnaz, Till Riedel, and Michael Beigl. 2024. “AutoAugHAR: Automated Data Augmentation for Sensor-based Human Activity Recognition.” Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies, 8(2), Article 48. DOI: 10.1145/3659589.**

- [作者大学存档和书目信息](https://publikationen.bibliothek.kit.edu/1000170751)
- [官方机构 PDF](https://publikationen.bibliothek.kit.edu/1000170751/152876184)
- [出版社 PDF](https://dl.acm.org/doi/pdf/10.1145/3659589)

核对机构记录、摘要及检索返回的正文片段；本轮机构 PDF 下载返回 HTTP 503，未把它计为完整精读。该文使用两阶段梯度优化选择增强策略，面向跨人泛化，并明确关注保持标签语义。因此“自动挑增强”本身不是空白。相反标签之间的可生成性、与直接购买目标标签的同成本比较，仍不同于其既定目标。

### 4. MADA 已有 few-shot HAR 自动加权增强

**Anna Vettoruzzo, Mohamed-Rafik Bouguelia, and Thorsteinn Rögnvaldsson. 2025. “Efficient few-shot human activity recognition via meta-learning and data augmentation.” Neural Computing and Applications, 37, pp. 19461–19477. DOI: 10.1007/s00521-025-11408-x.**

- [出版社全文](https://link.springer.com/article/10.1007/s00521-025-11408-x)
- [官方 PDF](https://link.springer.com/content/pdf/10.1007/s00521-025-11408-x.pdf)

已读开放正文的方法与实验，并下载 PDF。MADA 在元训练时学习模型初始化和增强权重，测试新受试者与新活动的 1-shot、5-shot 适配，强调增强应保留类别。其权重来自元训练任务分布，并非每个新动作对仅靠两份目标样本重新识别标签互换规律。若本项目选择器只是给几种增强加权，应直接解释与 MADA 的问题设置差别；暂不必为先导验证完整复现其神经网络系统。

### 5. Chirality in Action 已有“相反动作作为时间理解检验”

**Piyush Nitin Bagad and Andrew Zisserman. 2025. “Chirality in Action: Time-Aware Video Representation Learning by Latent Straightening.” Advances in Neural Information Processing Systems, 38 (NeurIPS 2025). DOI: 10.52202/085713-3102.**

- [正式会议记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/858f1667023b82fdb4b3701acf7f6b7c-Abstract-Conference.html)
- [正式会议 PDF](https://papers.nips.cc/paper_files/paper/2025/file/858f1667023b82fdb4b3701acf7f6b7c-Paper-Conference.pdf)
- [作者大学记录](https://www.robots.ox.ac.uk/~vgg/publications/2025/Bagad25b/)

核对正式出版信息、研究设置与方法概述，并下载 arXiv 版本全文。该文将开关、接近远离等相反动作作为时间敏感性测试，提出潜空间轨迹拉直方法。其存在说明这一问题有研究意义，也限制了“首个相反动作评价”的广泛宣称。可以借鉴其把物体类别与时间方向分开评价的思路，但 IMU 合成节约标注的问题并未由视频嵌入结果回答。

### 6. 机器人领域已经筛选“可完全反演”和“部分反演”

**Yunpeng Jiang, Jianshu Hu, Paul Weng, and Yutong Ban. 2025. “Time Reversal Symmetry for Efficient Robotic Manipulations in Deep Reinforcement Learning.” Advances in Neural Information Processing Systems, 38 (NeurIPS 2025). DOI: 10.52202/085713-4778.**

- [正式会议记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d20e3c35bedb17a9f6f01fc434a30fa3-Abstract-Conference.html)
- [正式官方 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/d20e3c35bedb17a9f6f01fc434a30fa3-Paper-Conference.pdf)
- [作者项目页](https://jyp9961.github.io/TR-DRL_project_page/)

已核对正式出版、§4.1–4.3 的公式与例子。TR-DRL 对开关门等任务使用前向/逆向动力学模型筛选可反演转移；物体状态可逆但机械臂握持或关节状态不可逆时，只借用部分可逆性。其“关门可以推、开门需先握住拉”的例子直接提醒本项目：对象状态相反不保证身体动作轨迹相反。这是可迁移的设计资源，也意味着不能声称第一次发现部分可逆性或第一次筛选反向轨迹。本项目的区别是被动佩戴传感、少真实目标标签以及识别/标注成本，而不是机器人控制。

### 7. 等变性、偶奇分解与数据中对称性破缺不是新理论

**Taco Cohen and Max Welling. 2016. “Group Equivariant Convolutional Networks.” Proceedings of the 33rd International Conference on Machine Learning, PMLR 48, pp. 2990–2999.** [正式记录](https://proceedings.mlr.press/v48/cohenc16.html) · [官方 PDF](https://proceedings.mlr.press/v48/cohenc16.pdf)

**Rui Wang, Elyssa Hofgard, Han Gao, Robin Walters, and Tess Smidt. 2024. “Discovering Symmetry Breaking in Physical Systems with Relaxed Group Convolution.” Proceedings of the 41st International Conference on Machine Learning, PMLR 235, pp. 50599–50621.** [正式记录](https://proceedings.mlr.press/v235/wang24y.html) · [官方 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wang24y/wang24y.pdf)

前者为使用群对称性减少样本复杂度的标准来源；后者明确学习数据容许的等变程度，并研究摆系统的时间反演对称性破缺。这里只核对其研究问题和正式摘要，不声称已复现或完成全部证明审查。将本项目写成全新“对称性框架”没有依据；把标准工具用来解释并修正一个有明确标签成本的 IMU 失配问题，可以成立。

近期还有 **Yoshihiro Maruyama. 2025. “Learning with Category-Equivariant Architectures for Human Activity Recognition.” arXiv:2511.01139.** [原始预印本](https://arxiv.org/abs/2511.01139) · [PDF](https://arxiv.org/pdf/2511.01139)。它编码时间平移、正增益与传感器层次，尚不等同本项目的反类生成；本轮未核实正式录用，按预印本标记。这项近邻也说明“首个等变 IMU HAR 模型”不可采用。

## 物理公式成立的准确范围（本轮独立推导）

设 `r(t)` 为传感器在世界坐标的位置，`R(t)` 将传感器坐标旋转到世界坐标。理想加速度计比力为

\[
f(t)=R(t)^T\big(\ddot r(t)-g\big),\qquad
[\omega(t)]_\times=R(t)^T\dot R(t).
\]

对于严格逆行同一位置和姿态轨迹，令 `r_rev(t)=r(T-t)`、`R_rev(t)=R(T-t)`，则链式法则给出

\[
f_{\mathrm{rev}}(t)=f(T-t),\qquad
\omega_{\mathrm{rev}}(t)=-\omega(T-t).
\]

这是正确的运动学关系，重力无需另外变号。但它只说明“如果执行这个逆轨迹，理想仪器该读到什么”，没有证明人类执行标签为“关”的动作就沿这个轨迹，也没有证明摩擦、握持、接触、姿态、速度安排与回程可忽略。

有陀螺仪常值偏置 `b` 时，实测 `z=ω+b` 的正确对应为 `z_rev=2b-z(T-t)`；直接取负把传感器偏置也翻号。无需因此否定现有结果，但要通过静止段估计偏置并补充偏置处理对照，尤其检查模型是否学习合成样本的偏置特征。不同自然执行速度也不能仅靠重采样消除：若采用一般时间映射 `φ(t)`，位置二阶导还含 `φ''(t) r'(φ(t))` 项。相位对齐是一种表示，不等同于物理速度校正。

## 骨架解释中最需要纠正的一点

**净位移/路径长度很小不等于不可倒放。** 这一指标只反映首末状态接近，对动作方向缺乏辨别力。

1. 完整圆周的净位移是零，但时间倒放恰好把顺时针变成逆时针。这是“闭合轨迹所以倒放失败”的直接反例。
2. 对称的沿直线出去再回来，完整轨迹可以在倒放后几乎不变；这种情况确实可能使第一下的语义方向不交换。
3. 所以 UTD 的左右挥手和顺逆画圈必须分别分析。两者都闭合、两者目标召回都为零，不能据此认定机制相同。

本目录 `closed_path_counterexample.py` 给出两条解析轨迹的可复现计算，只是逻辑反例，不是新人体实验。后续骨架分析应测有向面积/绕行方向、起始相位和准备/主动作/回程，比较真实反类与倒放来源类。骨架手部位置不能直接代替 IMU 的三维姿态轨迹，若手部旋转不一致仍会破坏角速度映射。

## 新结果对应的最简等变解释

令 `T` 为物理反演，`T²=I`。任意表示 `h` 都可作标准二元群投影：

\[
h_+(x)=\frac{h(x)+h(Tx)}2,\qquad
h_-(x)=\frac{h(x)-h(Tx)}2.
\]

于是 `h_+(Tx)=h_+(x)`、`h_-(Tx)=-h_-(x)`。这是代数恒等式，不是本项目发明。对六轴均值，偶部分就是加速度均值，奇部分就是角速度均值。对均值表示，倒转时间根本不改变数值，所以“倒放并翻转角速度”和“只翻转角速度”严格等价。

因此 UTD 均值结果支持**定向统计可以跨反类转移**，却不能单独证明时间顺序合成的增量。下一轮需要保留 sign-only、普通倒放和物理倒放三方对照。还需区分是否只能在固定佩戴方向上使用；对象、铰链、拉推方式或身体坐标改变后，标签“开”对应的方向统计可能改变。这是对已有新家具失效的候选解释，不是已经验证的事实。

适合的路线是将固定的少量表示和是否增强一起选择，并保留原始真实模板选项；没必要为一个二元群先搭复杂等变神经网络。若简单奇偶统计已足够，贡献可以是可解释的数据复用方法与边界，而非网络结构。

## 有价值且可以检验的联系

### 运动学可实现、语义互换、统计收益是三个问题

物理公式正确 → 不保证生成目标动作；生成目标动作 → 不保证训练有效；在已知家具上训练有效 → 不保证新家具上有效。对这一链条做分层评价，可以解释“强物理先验仍失败”，而不把所有失败归为数据噪声。

可以把选项明确为真实模板、全段物理反演、主动作阶段反演。选择器必须包含“不增强”的选项。评价目标应是相同真实标注量下测试效用，不能只判断合成波形看起来像目标。

### 正例不是独立成功类型，反例也不是独立机制

七件家具增加实例多样性，但仍来自一间厨房、四人；坐站、挥手、画圈只有三类机制且佩戴位置不同。检验“哪类动作可合成”的规则需要在留出的动作对或新的采集条件上成立，不能将同一动作的几百次重复当作几百个机制证据。

### 标注预算要看最强简单替代方案

两条目标动作已使模板接近满分时，证明物理增强优于普通倒放不足以支撑节约标注。必要的对手是同一批真标签下的类均值模板、最近邻/DTW、直接双向训练及不带标签互换的普通增强。对复杂的元学习或生成模型投入应晚于简单替代方案比较。

## 下一轮能够改变判断的证据

优先次序是：利用本轮表示对照修正原先的不可逆解释；检验真实模板之外的净收益；把固定的规则迁到独立厨房。偏置、裁切等是必要候选解释而非现成结论；主审本轮的对照未修复完整相位失败，不能写成已发现偏置错误。独立厨房很有价值，但仅多出两个成功比例、不检验规则和强基线，不会自动使工作达到期刊贡献。

一项可发布的紧凑贡献，可以是一个受约束的基准与可验证的策略：给定少量校准标签，决定使用反演还是直接真实模板，报告单位标注收益与失败边界。若新环境中普通模板一贯更好，则应收缩为动作增强有效性实证研究，或停止方法线；不应靠再加网络模块掩盖决策价值不足。

## 检索范围与限制

本轮检索词覆盖 wearable/IMU time reversal、inverse/opposite actions、label-changing augmentation、few-shot augmentation selection、phase/chirality。重点追查官方论文与作者机构记录。没有找到与这里完整设置完全相同的原始 IMU 论文，但这不构成“全球首次”的证明。最新可用信息按 2026-12-02 检查。下载的文献放在忽略目录中用于核对，不随仓库重新发布论文 PDF。
