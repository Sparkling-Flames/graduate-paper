# 哪些真实接入流程把 g 和 m/s² 混在一起？

核查日期为 2026-12-01。最接近手机去重力信号的是一个有版本修复记录的跨平台采集接口。另有一项 HAR 生成器的数值尺度可从原始录制一直核到冻结分类器，还有导航项目作者亲自说明公开数据包与默认驱动差了一个重力因子。三类材料回答的问题各不相同。

## 1. 手机采集接口确有修复，直接涉及去重力信号

Flutter 包 **motion_core** 的 0.0.5 版于 2025-07-14 发布。检查发布包内 `ios/Classes/MotionCorePlugin.swift` 第 66、74 行，程序直接把 Core Motion 的 `userAcceleration.x/y/z` 传给统一接口。维护者在 2026-09-05 发布的 0.1.0 版明确将其列为跨平台修复：此前 iOS 输出以 g 为单位，Android 输出以 m/s² 为单位，两者符号约定也不同。新版 iOS 文件 `ios/motion_core/Sources/motion_core/MotionCorePlugin.swift` 第 244、248–250 行，在写入三个去重力通道时显式乘以负的标准重力。若将两个版本或两类手机的旧记录直接拼接，符号和尺度都会发生变化。本项目的方法使用 RMS，能处理的只是尺度。另一个部署前提是旧版统一 payload 没有新版新增的 `rotationRate` 字段；只保存该旧 payload 的用户需要独立陀螺记录才能运行双传感器方法。[维护者发布说明，0.1.0](https://pub.dev/packages/motion_core/versions/0.1.0/changelog) · [0.0.5 实际发布源码](https://pub.dev/api/archives/motion_core-0.0.5.tar.gz) · [0.1.0 实际发布源码](https://pub.dev/api/archives/motion_core-0.1.0.tar.gz)

**证据等级：发行版前后代码和维护者修复说明一致。** 可写“同一移动采集接口曾在 Android 与 iOS 下返回单位不同的去重力加速度”。我们没有用该插件实际采集，也未查到受影响的 HAR 现场误判数。

## 2. 真实 HAR 处理链可复算单位与下游后果

HAPT 源数据的原生加速度以 g 为单位。SwAV-HAR 提交 `09cb25277f185b0701f4960a3b3704c0609025de` 的生成器从 HAPT 文件读出三轴，对加速度高通，将六轴从 50 Hz 重采样到 20 Hz，然后保存三秒窗。这些运算保留输入加速度的数值尺度；它没有乘 9.80665。相对地，DAGHAR 基准统一加速度到 m/s²。另一项独立的八库 HAR 研究也明确标注 HAPT 使用 g，并描述同一转换。因此问题的位置可以精确写成“该公开生成器的去重力 HAPT 数值与 DAGHAR 预训练模型的输入单位不一致”。[UCI HAPT 原始发布](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions) · [固定版生成器](https://github.com/discovery-unicamp/swav-har/blob/09cb25277f185b0701f4960a3b3704c0609025de/src/datasets/standardize_hapt.py#L135-L153) · [DAGHAR](https://doi.org/10.1038/s41597-024-03951-4) · [独立八库研究](https://doi.org/10.1007/s13042-025-02569-1)

本项目已把上述生成器接到公开模型上做独立重分析。以 DAGHAR-UCI 的六个源测试受试者划分评价五个共同动作，806 个相同窗口上，冻结 DIET ResNet-SE5 从 186/806 正确变为 767/806；六种冻结架构均提高。这是使用真实原始 g 数据及真实冻结权重得到的下游配对结果。该组合的运行、选择受试者及报告属于本项目，不应写成作者撤回、承认原成绩有误、或已复现原报告的相同检查点与划分。[本项目的运行协议](../../prompt_cycle_20261130/design/unit_transfer/protocol.md) · [逐模型结果](../../prompt_cycle_20261130/design/unit_transfer/scores.csv)

## 3. 导航作者确认公开示例与默认采集路径不同

2021-08-03，R²LIVE 的使用者指出 `harbor.bag` 的 `/livox/imu` 看起来是 SI，而默认 Livox 驱动用 g。项目成员随后确认，其真实数据采集用过修改版发布器，发布 IMU 时已乘重力幅值，并在当天公开驱动。核查其仓库提交 `264238bc71dc85e2272ccde8e4a51deaff025e99` 的 `lddc.cpp`，第 618–620 行先复制三轴，随后三轴均乘 `g_val`，该版常数为 9.805。此例具体说明接到同一话题名的消费者为何会面对两种约定。数据来自带重力 IMU，作者同时改过 LiDAR 时间戳，此处不归因其导航精度，也未把该包作为人体动作数据测试。[作者回复](https://github.com/hku-mars/r2live/issues/36#issuecomment-891888281) · [作者当天公开驱动](https://github.com/hku-mars/r2live/issues/36#issuecomment-891931788) · [固定版三轴转换](https://github.com/ziv-lin/livox_ros_driver_for_R2LIVE/blob/264238bc71dc85e2272ccde8e4a51deaff025e99/livox_ros_driver/livox_ros_driver/lddc.cpp#L618-L644)

相关的 Livox **第二代** ROS 驱动有另一个可核查的接口例子。Mid-360 官方协议规定加速度载荷为 g，ROS `sensor_msgs/Imu` 规定消息的加速度为 m/s²。固定驱动提交 `6b9356cadf77084619ba406e6a0eb41163b08039` 的接收层从设备载荷直接复制加速度；发布层又将这些数原样赋给 `linear_acceleration`。所以该版本在该链路上与 ROS 单位约定不一致。2024-12-11 的 issue #157 是用户报告，查阅时仍开着；2025-12-23 留言中静置约 1 的观察来自另一名使用者。芯片说明、两个赋值和 ROS 契约足以复核版本行为，无需把报告当成官方修复或自己的实机测试。[设备协议](https://github.com/Livox-SDK/livox_wiki_en/blob/master/source/tutorials/new_product/mid360/livox_eth_protocol_mid360.md) · [接收层](https://github.com/Livox-SDK/livox_ros_driver2/blob/6b9356cadf77084619ba406e6a0eb41163b08039/src/comm/pub_handler.cpp#L122) · [发布层](https://github.com/Livox-SDK/livox_ros_driver2/blob/6b9356cadf77084619ba406e6a0eb41163b08039/src/lddc.cpp#L493-L495) · [ROS 消息契约](https://docs.ros.org/en/noetic/api/sensor_msgs/html/msg/Imu.html) · [用户报告](https://github.com/Livox-SDK/livox_ros_driver2/issues/157)

## 对 HAR-PMD 实验的含义

这些案例证实单位错配在真实发布软件中出现过，且直接涉及去重力手机加速度。它们支持把接口格式和版本写入核验设计。它们不提供现实中错误录制的流行率，也没有给出适合把 1%、10%、50% 中任何一档当作现场默认比例的证据。在 HAR-PMD 上，发布的 SI 是实际编码，除以 9.80665 是同一录制的人工对照。应将“有现实出处的故障模式”“在真实 HAPT 原生单位上的下游反事实”和“HAR-PMD 人为编码下的核验能力”分别表述。真实应用可保留原始重力、设备型号、平台与插件版本时，应一并保留，那些字段比回溯猜测可靠。
