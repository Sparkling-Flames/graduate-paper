# Attoumi 原任务和派生表的来源核查

核查日期 2026-12-02。按本地《4文献阅读--方法深入学习提示词》单独阅读 Attoumi 等人的 2025 年 Computing 论文，依次检查工程问题、比较方法、具体操作、工作机制和实例。论文用单个 ExtraTrees 分类器从多模态手机数据预测“动作＋情境”，合并了原本分开的动作和情境分类任务。本文复核关心改变加速度处理后，这个已发表任务的逐条判定会怎样变化。[论文](https://doi.org/10.1007/s00607-025-01548-2) · [固定版本代码](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/tree/6f46185013cfa568c6813e2ce55938abe7f0306b)

## 输入能否直接取得

出版社 Data availability 指向 UCSD。作者仓库可达的 13 次提交共出现六个不同文件名，内容全部为 README 或笔记本；无 GitHub release、tag、其他公开分支。作者账号另有两个医学分割仓库。Crossref 本篇记录的 relation 为空。在 Springer 文章页面未发现补充数据下载，按 Attoumi 在 Zenodo 的创建者字段及 Hugging Face 的数据集名查询也没有命中。以上渠道未取得三张作者汇总表。这不排除其他名称的镜像或作者另存档。[出版社](https://link.springer.com/article/10.1007/s00607-025-01548-2) · [作者仓库历史](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/commits/main/) · [Crossref](https://api.crossref.org/works/10.1007/s00607-025-01548-2)

三个窗口长度的汇总 CSV 是笔记本 02 的**输出**。公开分类笔记本 03 的已保存结果只需要其中一张，即 5s.csv。UCSD 的官方 60 人原始加速度、音频 MFCC、绝对位置、原始多标签才是从头再生成它的四类输入；与官方已经计算好的特征表口径不同。[ExtraSensory 官方入口](https://extrasensory.ucsd.edu/)

## 5 秒表的精确口径

- 每个加速度文件按连续 200 行非重叠切窗，尾部不足 200 行丢弃。22 种统计量乘以三轴得到 66 列。极值位置取 pandas 原始行索引，第二个子窗仍保留从 200 开始的索引。作者代码使用名义 40 Hz × 5，而非逐个重算采样间隔。
- 每个时间戳对应的音频文件在全部 MFCC 帧上计算 mean、std、min、max。13 维各算一次，共 52 列。同一时间戳内多个加速度子窗共享这些音频特征、位置和标签。
- 实读本地官方 ZIP，60 份原标注表头完全相同，去除名称含 PHONE 的列、timestamp、label_source 后剩 104 个原标签。官方位置列依次为 timestamp、latitude、longitude。合表顺序是 66 加速度、timestamp、52 MFCC、latitude、longitude、104 原标签、classe。笔记本 02 删除零基列 [120:225]，正好覆盖 longitude 和 104 个原标签。再删 timestamp，删除任何剩余列为空的行。03 中移除目标 classe 后，模型实际看到 **119 列，即 66 加速度、52 MFCC 和 latitude**。
- 15 个类别条件按字典顺序依次赋值。例：同时满足 WALKING、OUTSIDE、TALKING 的一条记录最终归入 Walking + Talking。该顺序有实际影响。用 02 的 15 条条件直接检查 60 人全部 377,346 个官方原标签时间戳，139,863 个至少命中一个条件。其中 4,453 个同时命中多个条件，分布在 29 人；单“首选 Walking + Outside、末选 Walking + Talking”就有 2,448 个。这些是检查传感器完整性之前的时间戳，不能换算成分类测试行数。
- 03 对行做分层 70/30 切分，seed=42。ExtraTrees 用 8 棵树、entropy、balanced 类别权重、sqrt 候选特征和 seed=1。原作者笔记本保存的测试集共 137,026 行，accuracy 0.9710、macro F1 0.9326。抽取和汇总都使用未排序的 os.listdir，而且汇总后删除 timestamp，未保留人员标识；只从公共原始数据重新运行即使取得相同样本数和随机种子，也缺少复核原来每条测试行身份的映射。

## 这些细节对新实验的含义

同一源记录的多个传感窗可能落入原切分的两侧，多个输入特征在这些行上完全一致。原结果对应行级随机评估。分析单位修正效应时，应冻结同一切分和测试行，采用按人或按源记录分组的结果分别回答新对象上的效应，同时列出真实受试者数、源记录数和 200 行子窗数。若只取得部分原始录制，就明确公布子集选择与可支持的标签，不能把子集分数直接与 97.10% 相减来估计误差变化。
