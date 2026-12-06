# 冻结学生表示后重拟合线性头：原始文献与解释边界

## 判断

**这项诊断有直接的方法依据，适合当前本科论文，但它测量的是冻结表示能否被训练所得的线性读出利用，不是表示所含信息的总量。** 应在全部原外折验证片上评价，再将49条持续误报作为预先确定的描述性子集；不能仅按这49条的恢复数判断成功。

## 原文实际支持什么

**Alain 与 Bengio [1]** 用独立训练、梯度不回传到原网络的线性分类器探测中间特征，明确区分线性可读性和信息论意义的信息量。扩展版§3.2讨论线性softmax交叉熵的凸优化，§3.3指出验证表现比训练表现更有解释价值。它支持冻结32维特征再拟合分类头；没有承诺所有已存在的信息都能被有限样本线性探针读取。

**Kang 等 [2]** 把表示学习和分类器学习分开；其§4的cRT冻结表示，重新初始化并训练线性权重和偏置，使用类别均衡采样。实验对象是ImageNet-LT、Places-LT、iNaturalist等长尾任务。这支持检查“表示与最后决策边界是否都需要改变”，但不能证明本项目误报来自长尾分布，也不能据此自动给主探针加入类别均衡权重。

## 对本轮设计的直接含义

主探针宜保持原经验类别比例，只在外折训练片上拟合标准化、线性权重、偏置和预定正则；卷积层、BN状态及输入保持冻结。原图与翻转按原训练分布纳入，翻转不能被当作另一条独立视频。所有方法都在同一批折外原始视图上评价F1、AUC、NLL及两类纠正/新增错误。

还应加入原学生margin的一维正仿射控制。设原输出为

\[
m(h)=w_0^Th+b_0,
\qquad m_{1D}=a\,m(h)+b,\quad a>0.
\]

这是本项目的代数分析：其排序不变，折内AUC不变，而默认决策相当于把原margin阈值移至\(-b/a\)。完整线性头允许重新组合32维特征。一维控制可检验多少改善能由原有分数方向上的尺度/截距变化达到；**只看F1改变不能排除阈值因素，应同时查看AUC和逐片排序。** 两个已拟合模型的差也不是精确的因果机制分解。

如果重拟合头在未参与拟合的外折片上取得净改善，支持“现有表示包含在该协议下可被另一个线性读出利用的预测信息”。这不证明原模型已经理解动作语义，更不证明其使用的是动作而非背景。如果失败，只能说该线性读出、正则、训练样本和分组条件下未恢复，不能断言表示没有相关信息、学生容量不足或必须换网络。若只在训练片改善而折外不改善，应优先解释为未显示泛化读取收益。

49条片是按既有模型错误挑出的子集，存在单向的恢复机会；7条小提琴片来自同一素材组，也不能算7次独立泛化证据。需同时报告全体折外片的新错及素材组层面的变化，且不以它们选正则或阈值。重拟合头若改为硬标签CE，也同时改变了原蒸馏头的目标、正则和优化过程，不能只归因于原头“没有收敛”。

## 完整引用与PDF

[1] **Guillaume Alain, Yoshua Bengio. 2017. _Understanding Intermediate Layers Using Linear Classifier Probes_. 5th International Conference on Learning Representations (ICLR), Workshop Track Proceedings.** [会议官方PDF](https://openreview.net/pdf?id=HJ4-rAVtl)。扩展预印本为arXiv:1610.01644v4，2018-11-22：[扩展版PDF](https://arxiv.org/pdf/1610.01644v4)。本次核验了会议版摘要与§1–2，以及扩展版§3.1–3.3；引用时不要把2018扩展版误标成2017主会论文。

[2] **Bingyi Kang, Saining Xie, Marcus Rohrbach, Zhicheng Yan, Albert Gordo, Jiashi Feng, Yannis Kalantidis. 2020. _Decoupling Representation and Classifier for Long-Tailed Recognition_. International Conference on Learning Representations (ICLR).** [会议官方PDF](https://openreview.net/pdf?id=r1gRTCVFvB)；[作者预印本PDF，正文标明ICLR2020](https://arxiv.org/pdf/1910.09217v2)；[作者机构页面](https://ai.meta.com/research/publications/decoupling-representation-and-classifier-for-long-tailed-recognition/)。本次核验摘要、§1的贡献、§4的cRT定义及§5实验范围。

访问说明：OpenReview直接打开触发浏览器验证，本次会议文本核验使用搜索工具已索引的官方PDF片段，长文核验使用上述作者arXiv原文；没有使用第三方摘要代替主文。
