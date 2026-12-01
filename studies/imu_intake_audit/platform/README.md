# Waterloo DSA 的手机系统、采集器和文件单位

DSA 给出了一个真实的复用情形。发布包内的线加速度三轴没有单位，随包的 Markdown 和 PDF 也只给传感器名称、去重力定义和 50 Hz。18 人参与的这套实验使用过五款 Android 手机和 iPhone 7。取全包得到 4,012 个配齐总加速度、线加速度及角速度的录制路径，其中 16 个是另一路径下相同的线加速度与角速度文件，先按压缩包自带的文件大小和 CRC 寻找候选，再逐字节比较去重，两路组合共 3,996 份。发布者保留了采集器和设备目录，所以拿到原始交付的读者还可以查原论文及采集器实现。[原始发布说明与下载](https://github.com/cryspuwaterloo/DSA-Framework#dsa-dataset) · [公开归档](https://drive.google.com/file/d/1-a3W_XmUw8uKymLW97hPEaMpmBWT9Z-r/view)

## 42 份 iPhone 录制已经换算过

在 2019–2020 采集期开始前和结束前两个 Phyphox iOS 代码快照中，导出程序均把 Core Motion 的三轴 userAcceleration 乘 −9.81，并直接使用 rad/s 的 rotationRate。负号是坐标约定，幅度已是 SI。研究数据保留了 PhyPhox 的目录名，未列出每部手机安装包的精确版本。假如仅凭 iPhone 型号一律按 g 再换算，会损坏这 42 份独特录制。DSACollector 的 2,999 份都是 Android；原论文第 4.2 节说使用 Android 软件线加速度，图 2 明标 m/s² 和 rad/s。自制采集器的完整源码并未随包发布。[采集前代码](https://github.com/phyphox/phyphox-ios/blob/33632ba624770433ffecc920afa220eacc0ea3d3/phyphox%20iOS/phyphox/Experiments/Data-Input/ExperimentSensorInput.swift#L275-L286) · [采集期末代码](https://github.com/phyphox/phyphox-ios/blob/5d7a88fec836493e198d41ce54a4014d0540d27f/phyphox-iOS/phyphox/Experiments/Data-Input/ExperimentSensorInput.swift#L332-L337) · [DSA 原论文](https://www.usenix.org/system/files/soups2022-chen.pdf) · [Android 通道规范](https://source.android.com/docs/core/interaction/sensors/sensor-types) · [Phyphox 通道定义](https://github.com/phyphox/phyphox-experiments/blob/master/linear_accelerometer.phyphox)

还可用发布包的第三路信号作核验。把原始含重力加速度在时间上插值到同一段线加速度采样点，计算两者之差。将该差向量的模长与 9.80665 m/s² 的偏差取绝对值，再在段内取中位数。两次计算只改变线加速度的单位假设。这个诊断用到总加速度；做盲判的算法只能看线加速度和角速度。读数来自两路传感器的时间差、滤波和估计误差均可能增大残差。

| 去重后的真实录制 | 份数 | 保持原数值的残差中位数 | 线加速度乘 9.80665 后的残差中位数 | 绝对差至少 0.5 m/s² 且较差分支残差至少翻倍 |
|---|---:|---:|---:|---:|
| iPhone 7 | 42 | 0.120 | 1.282 | 42 |
| 五款 Android 手机 | 3,954 | 0.100 | 2.016 | 3,790 |
| 全部 | 3,996 | 0.101 | 2.005 | 3,832 |

上述各行先按录制求残差，再按录制等权取中位数。全部 3,996 份中，保持线加速度原数值所得残差都较小。42 份 iPhone 的最小逐份差也有 0.848 m/s²；32 份至少为 1 m/s²。另有 164 份 Android 的逐份差在 0.100–0.499 m/s² 间。表中 0.5 和翻倍是查看数值后用于描述分离程度的条件，独立依据来自采集器和原论文。[残差与多个差值阈值](physics_summary.csv) · [每条路径的匿名记录](recordings.csv.gz)

## 96 秒固定规则实际能处理多少

| 采集器 | 手机 | 去重录制数 | 能取连续 96 秒 |
|---|---|---:|---:|
| DSACollector | Google Pixel、Pixel 3 | 1,559、350 | 2、1 |
| DSACollector | Huawei P9、Redmi、Samsung S8 | 330、330、430 | 0 |
| Phyphox | Google Pixel、Samsung S8、iPhone 7 | 547、408、42 | 0 |

仅 3/3,996 份达到既有连续时长要求。对这 3 份原数值运行冻结的逐窗比值、去均值比值、分路中位数、加速度上四分位、加速度树、双传感器树，各法强制判断均保持 SI。沿用 13/17 的自动预算，各法自动 2、待查 1，自动误放大均为 0。所有输入由作者实际发布。该库给出的是单侧 SI 的复用证据；任何一种波形方法都没有展示超过按来源查资料的增量。也不能把这些短动作首尾接起来构造新的 96 秒录制。[逐项决定](native_predictions.csv) · [先行协议](protocol.md)

本轮按本地文献阅读提示词 1 第 10 份逐项追问：混合了手机系统是否证明混合单位？这批真实文件的答案是否定的；信息缺口存在于单个 CSV 及压缩包文件说明，在追溯采集器后得到解决。更简单的判断能否替代波形？在本例可查公开出处且有伴随总加速度，保留来源比猜手机原生单位可靠。还差什么？尚无该队列曾被实际二次放大的历史日志，也没有该队列中确证原生 g 的另一半。[研究者结果与代码](audit.py)

交叉筛查另有两项。ExtraSensory 作者发布含重力手机加速度、重力和角速度的独立文件，每分钟录约 20 秒，原生去重力波形未作为独立公开下载项。MATLAB Mobile 标准加速度通道为含重力的 m/s²。两者没有进入上表的录制分母。[ExtraSensory 下载项](https://extrasensory.ucsd.edu/#download) · [MATLAB Mobile 传感器定义](https://www.mathworks.com/help/matlabmobile/ug/sensor-data-collection-with-matlab-mobile.html)

复算命令如下。第二个文件用于重建既有 UCI 参考值和模型，应位于项目的 data 子目录。脚本仅输出匿名序号、采集器、机型和物理统计，匿名序号由发布路径排序产生。

```shell
python -B studies/imu_intake_audit/platform/audit.py data/imu_intake/dsa_dataset.zip data/DAGHAR_standardized_v2.zip
```
