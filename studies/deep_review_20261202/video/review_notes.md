# 导师所列视频数据与本科/期刊研究迁移核查

核查日期：2026-12-02。范围：原论文、作者项目页、官方实现和清单。没有下载视频/特征数组，没有训练模型。下面所有建议均为研究判断，不是新识别成绩。

## 结论

1. 本科如采纳导师方案，建议 RLVS 先探索，RWF-2000 作第二验证；RWF 当前作者已撤下视频下载，只有在导师有可用原版及官方划分时才立即上第二集。先完成 RLVS 的固定实验，不需要同时启动五个库。
2. 这是从惯性 HAR 转到视频打斗/暴力识别，输入和计算管线都会变化；可以保留教师-学生压缩问题、蒸馏损失及评估框架，不能把已有 1D CNN 惯性网络只换文件路径就算迁移。
3. 换库不是过拟合诊断。独立样本单位从传感器人/录制改为视频及原始来源，帧数多不等于独立场景多。冻结预训练视觉编码器再训练小头，可用于先判断是否有可学信号，但压缩这个头不等于压缩端到端系统。
4. 期刊单位与共享来源评估方向不需要随本科换数据。XD 有可用的自然多时间支持和共享测量结构，适合补独立核验候选；它不提供加速度单位问题的直接复现。

## 五个数据集

| 数据 | 核定任务、规模、模态 | 划分、获取和特征 | 建议 |
| --- | --- | --- | --- |
| RWF-2000 | 2,000 个5秒监控短片，暴力/非暴力各半。RGB；原方法用从视频算出的 optical flow，不是第二物理传感器。 | 原论文80%训练、20%测试，即1600/400。作者称按原始监控来源控制划分，并查相似片段。当前官方README写因隐私要求不再提供视频。提供预处理、Keras网络和模型，不能把预处理生成npy说成现成官方预提取特征包。 | 适合短片分类蒸馏第二验证；获取先决条件明确。 |
| RLVS | 2,000个短片，1,000暴力/1,000非暴力，YouTube街头打斗和其他行为。原论文VGG16+LSTM视觉分类。 | 作者Kaggle卡片目前可经API读取，数据大小元信息约1.95GB。未核定统一官方固定split文件或官方预提取特征；不能搬任意Kaggle notebook的随机划分当官方协议。没有足够证据将其原版视作规范视听同步库。 | 最直接的第一探索库。自行冻结clip/source分组manifest；报告训练、验证、测试怎样产生。 |
| HF | 1,000序列，Hockey Fight二分类，单一冰球场景。原论文STIP/MoSIFT+Bag-of-Words。 | 原论文Springer元信息核定；旧作者下载页不可访问，用户给Kaggle镜像本轮访问受限。未验证统一固定split/特征包；不要把后续论文的5折习惯冒充唯一官方划分。 | 实现检查可用，不宜作为解决泛化/过拟合的主证据。 |
| OWF | 用户旧AMP-OWF库README为TikTok 600个2秒短片，300/300；定位跨分布泛化。2026正式GVD论文版本为30,600段：TikTok300暴力+300正常，加监控30,000正常。二分类OOD/低先验评估，不是仅因名字Open World就等于开放集新类时序定位。 | 旧README有Google Drive；新论文原视频不公开、音频丢弃，CLIP ViT-B/16逐帧特征与来源元数据按申请提供。两个版本不能合并统计。新论文来源与类别关联明显：新增监控全是正常。 | 当前不优先；获取、版本和评估口径都比本科初步迁移复杂。 |
| XD-Violence | 4,754未裁剪视频、217h，audio+video；训练为视频弱标签、测试有事件起止帧。原论文用MIL做时序暴力检测，评价frame AP，不能直接当2000个短片二分类。 | 3954训练、800测试（500暴力/300正常）。官方提供VGGish audio和I3D RGB/flow预提取特征、代码。原方法已包含HL-Net指导只用过去的轻量HLC causal Conv1d分支及蒸馏损失。 | 有现成特征可低成本试验，但若本科目标是完整视频模型压缩，不应把仅压头写成端到端轻量化。最适合期刊扩展候选。 |

## 一主一辅的具体本科探索

优先 RLVS，获取 RWF 原版后加入第二验证。固定预训练、抽帧、分辨率、训练预算、验证选模和原始来源分组。第一次只比较教师、同结构学生CE、学生label smoothing、学生KD；记录训练-验证曲线、宏F1/平衡准确率及端到端延迟、内存、参数。参数少本身不保证延迟小。三到五种子足以判断最初是否值得继续；若KD不优于合理正则化学生，不需要通过不断换库追正结果。

### 用仓库本科现状校准建议

已核定的本科记录：studies/har_cnn_20261126/research/round5/cnn_experiments/results_review.md。目前CPU-only，学生406/1126/3526参数。UCI为17人train、4人val，官方test仍封存；默认CE teacher KD在各容量best80/best160均平均低于CE/LS。宽8 LS-teacher KD best160为94.0752%，直接LS93.2651%，相差0.8101个百分点；MotionSense best160 CE84.2321%、LS85.4374%、KD85.6048%，KD仅比LS高0.1674个百分点，test仍封存。这些数值来自已提交的本科结果表，本轮没有重新训练。

基于这些实际条件，不建议立即停掉IMU结果、重开完整视频系统。导师方案先作为RLVS的CPU可控试点：用现成冻结2D编码器抽取有限且固定的帧特征，检验是否出现可重复的教师-学生优势；不启动从头3D CNN、双流optical-flow或217小时原视频抽取。已有结果不能证明数据集有问题，反而说明教师训练目标、平滑和选模条件影响KD。晚期退化应先核对早停与泛化；在同4人开发split调多轮得到的小收益不能代替未触碰测试确认。若做头部试点，明确它检验的是给定视觉表示上的小模型，并不直接证明原像素到分类的端到端压缩。

若只能CPU，冻结视觉特征进行头部试验可先回答蒸馏是否改善泛化，但论文标题和压缩范围须如实限定。若有导师现成教师/特征/训练脚本，迁移价值会明显上升；GPU、算力和毕业时间未知时不能虚构训练天数或费用。

保留原IMU结果为完成的探索。若教师本身泛化差，KD会传递其误差；先查分组、标准化、标签、容量、早停/学习曲线，再决定数据迁移。一次新库高分不能反证旧库过拟合已解决。

## 本轮实际完成的 XD 清单核查

官方repo固定commit：f846d8cfc454943ec165bd2489b71e7dc0a1064d（2021-04-21）。快照和SHA256在xd_snapshot.json。

运行 audit_xd_manifest.py，只读作者清单与代码，不读特征数组。fetch_xd_manifests.py可按固定commit重新下载四份清单并校验SHA256；它不下载视频或特征：

- 训练：3954音频文件，19770 RGB crop文件；测试：800音频，4000 RGB crop。
- 每个clip恰好五个RGB空间crop。dataset.py以audio_list[index//5]为其复用一个audio feature文件；23770个crop的音频配对文件名0错误。
- 官方训练/测试相同clip ID为0。
- 用文件名__#之前的源前缀统计，184个源前缀跨划分共有（95个非v=名称、89个YouTube形式ID）；800测试clip有533个源前缀在训练出现。名称不是重新验证的真实源身份；同一电影的不同片段可属于正常clip泛化协议，不能据此宣称全部数据泄漏。
- 2396训练和495测试文件名可解析HH-MM-SS区间。2对同源文件名时间范围重叠：City.of.God.2002交17秒；Taken.3.2014交11秒。原始素材未读，故这是待核实的同源时间重叠线索，不能报告为已确认重复或已影响AP。

原论文特征支持：视觉24fps、16帧片段，约0.667秒；音频960ms滑窗，结束时刻对齐。因此不同模态的支持范围不同，但不是同一特征被横跨时间原样广播。五crop共享audio是确实自然存在的复用，官方group split把同clip五crop留同侧，因而是审计方法不应误判的负对照。

## 对期刊最有判别力的后续小实验

1. 固定上一轮来源恢复/列投票规则，不根据XD结果调参；输入盲化列名与clip ID后的真实feature表；ground truth保留clip、crop、source、time-support多层级。本轮已看过XD清单和结构，故后续只能称规则冻结后的外部特征检验，不能称整库从未接触的预注册盲发现。
2. 先区分同clip五crop音频复用、相邻snippet支持重叠、不同clip同电影背景、真正跨split重复四种关系。只会检测相等数值不能决定哪层需要分组。
3. 按官方clip split验证合法共享；对比source-held-out补充评估时，将两个任务口径清楚区分。真实源名需先确认，time-overlap候选先取原素材核验。
4. 固定同一测试集，做实际自然共享来源的训练替换/移除，度量处理方案或融合方案的选错损失；允许排名不翻转。不能人为复制整段audio再声称原公开基准自然存在整段复制。
5. 不把这些新视频内容硬塞进单位主稿核心；若独立检验成功，可作为跨模态外部检验，失败则报告单位/ExtraSensory结论的边界。

## 完整原始文献与入口

1. Ming Cheng, Kunjing Cai, Ming Li. 2021. RWF-2000: An Open Large Scale Video Database for Violence Detection. 2020 25th International Conference on Pattern Recognition (ICPR), 4183–4190. DOI:10.1109/ICPR48806.2021.9412502. 会议名2020，正式出版2021。官方作者稿PDF：https://arxiv.org/pdf/1911.05913 。作者库：https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection 。
2. Mohamed Mostafa Soliman, Mohamed Hussein Kamal, Mina Abd El-Massih Nashed, Youssef Mohamed Mostafa, Bassel Safwat Chawky, Dina Khattab. 2019. Violence Recognition from Videos using Deep Learning Techniques. 2019 Ninth International Conference on Intelligent Computing and Information Systems (ICICIS),79–84. DOI:10.1109/ICICIS46948.2019.9014714. 官方出版页：https://ieeexplore.ieee.org/abstract/document/9014714 。作者数据：https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset 。本轮未核定可开放下载的官方全文PDF；不造链接。Kaggle API原卡已存rlvs_meta.txt。
3. Enrique Bermejo Nievas, Oscar Deniz Suarez, Gloria Bueno García, Rahul Sukthankar.2011. Violence Detection in Video Using Computer Vision Techniques. Computer Analysis of Images and Patterns (CAIP2011), LNCS6855,332–339. DOI:10.1007/978-3-642-23678-5_39. 官方：https://link.springer.com/chapter/10.1007/978-3-642-23678-5_39 。本轮未取得官方开放全文PDF；
4. Peng Wu, Jing Liu, Yujia Shi, Yujia Sun, Fangtao Shao, Zhaoyang Wu, Zhiwei Yang.2020. Not only Look, but also Listen: Learning Multimodal Violence Detection under Weak Supervision. Computer Vision–ECCV2020,PartXXX,322–339. 官方PDF：https://roc-ng.github.io/XD-Violence/images/paper.pdf 。项目：https://roc-ng.github.io/XD-Violence/ 。代码：https://github.com/Roc-Ng/XDVioDet 。
5. Meng Tan,Rongqin Liu,Shengkai Zhou,Qingxiao Zheng,Ling Lin.2026. GVD: general violence detection via semantic differentiation and orthogonal supervision. Scientific Reports16,19510. DOI:10.1038/s41598-026-50832-4. 官方全文：https://pmc.ncbi.nlm.nih.gov/articles/PMC13287568/ 。官方PDF链接：https://pmc.ncbi.nlm.nih.gov/articles/PMC13287568/pdf/ （本轮工具遇验证码）。用户旧库：https://github.com/ResearchPaperCodes/AMP-OWF ，rawREADME已实际取得并存owf_readme.txt。
