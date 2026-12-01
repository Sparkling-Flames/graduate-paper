# ExtraSensory 的跨平台单位差异确实进入了公开论文的特征提取流程

Attoumi 等在 *Computing* 发表了基于 ExtraSensory 的人体活动与行为情境分类研究。我们读了作者同一固定提交的三个笔记本，并对其中的加速度特征重放了配对试验。**在来自 60 位用户的各一份公开开场录制上，通过论文流程计算出的三轴 RMS 可以辨出 59 人的手机平台。先按采集者声明把数据统一到 g，同一阈值把 60 人都归为 iPhone。** 结果直接说明原生单位差异可以进入下游特征。[下游论文](https://doi.org/10.1007/s00607-025-01548-2) · [采集者的设备与数据说明](https://extrasensory.ucsd.edu/)

## 代码实际把什么交给了下一步

1. 原笔记本遍历每个用户目录，以空格分割读取原生加速度，丢掉第 0 列时间，将后三列命名为 X、Y、Z。按每 200、400、800 行构建不重叠窗口并计算均值、标准差、能量、RMS 等统计量。这一段没有平台单位换算。其“5、10、20 秒”是按 40 Hz 标称采样率计行，代码没有按真实时间戳重采样。产出第一阶段的文件名仍含用户标识，可关联原作者的设备清单。[固定版本的特征程序](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/blob/6f46185013cfa568c6813e2ce55938abe7f0306b/01-feature_extraction_extrasensory_5s_10s_20s.ipynb)
2. 第二本逐个读取这些 CSV，添加情境类别并删除一组位置靠后的列，按行合并全部用户后删除 timestamp。三轴 RMS 在前 66 个加速度特征内，因而被保留；代码没有把来源文件名或平台写入新列。最终导出 5s.csv、10s.csv 和 20s.csv。第三本实际读取 5s.csv，使用分类器进行行为情境识别，文件里存有分类步骤的输出。该修订公开三个笔记本和一份说明文档，未附这三张生成表。可以复现一条具体的来源键丢失路径；不能说用户实际取得了作者未提供下载的汇总表。[汇总与删除字段](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/blob/6f46185013cfa568c6813e2ce55938abe7f0306b/02-label_mapping_multiclass_extrasensory.ipynb) · [分类入口](https://github.com/hocine12300/Smartphone-Sensor-Fusion-for-Joint-Recognition-of-Human-Activity-and-Behavioral-Context-/blob/6f46185013cfa568c6813e2ce55938abe7f0306b/03-Proposed_Approach_classification.ipynb)

## 配对重放的尺度后果

沿用本轮 ExtraSensory 取样脚本选定的 60 个 opening 文件，平台取自官方交叉验证分割，而非从波形回推。对同一窗口先用原始数据算一次，再按官方约定将 Android 三轴都除以 9.80665、保留 iPhone 原值算一次。实际执行了上述固定提交的原版 extract_features 函数；同本目录独立 RMS 复算比较，420 个窗口的两种输入和三个轴全部数值相等。参与者间无混流，每人的短窗先取中位数，再按人计数。200/400/800 个采样点截窗方式与原代码一致，420 个窗口来自相同 60 份片段。[原文件选取程序](../extrasensory/samples.py) · [逐窗配对结果](extrasensory_reuse_windows.csv)

把三个轴的 RMS 取欧氏模长。它等于该窗三维加速度模长的均方根。按 g 与 SI 静止尺度的对数中点 √9.80665 ≈ 3.132 判定平台，大于阈值记为 Android。阈值按物理单位提前指定，没有利用任何人的标签调参。

| 窗长（标称） | 窗数 | 原数值判为 Android，实际 Android | 原数值判为 iPhone，实际 iPhone | 统一到 g 后判为 Android，实际 Android | 统一到 g 后判为 iPhone，实际 iPhone |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 秒 | 240 | 25/26 | 34/34 | 0/26 | 34/34 |
| 10 秒 | 120 | 25/26 | 34/34 | 0/26 | 34/34 |
| 20 秒 | 60 | 25/26 | 34/34 | 0/26 | 34/34 |

以 20 秒结果计，Android 的组中位数由 9.863 变为 1.006，iPhone 两次均为 1.003。固定阈值区分平台的准确率从 59/60 变为 34/60，后者就是全部猜 iPhone 的计数。三轴 RMS 取自实际论文流程，聚合三轴并预测平台是本项目新做的检查。原研究任务是活动与情境分类，本文未重训其模型、未改动其训练测试集，也未估计单位对其分类成绩的影响。这个案例保留总加速度，归档的是统计特征，不是失去重力参照且同时提供角速度的六轴文件。[按时长和平台的汇总](extrasensory_reuse_scores.csv) · [本次 RMS 重放程序](extrasensory_replay.py)

复算时先运行同级 extrasensory 目录下的原数据取样程序生成匿名 opening 缓存和 selected.csv，然后运行 python -B extrasensory_replay.py CACHE。核对第三方实现时，从固定提交 01 笔记本第一个代码单元取出 extract_features，将函数作为 replay(cache, feature_function) 的第二个参数传入。程序会比较每窗原生与统一单位输入的三轴结果。
