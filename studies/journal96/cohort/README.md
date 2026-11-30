# RIDI v2 原始采集与时钟核验

RIDI 是 Yan、Shan 与 Furukawa 为惯性导航收集的独立手机数据。作者在原文图 1 给出角速度的 rad/s 和线加速度的 m/s²，第三节说明使用 Tango 手机与 Android API。作者采集应用分别读取 `TYPE_ACCELEROMETER`、`TYPE_GYROSCOPE`、`TYPE_GRAVITY` 和 `TYPE_LINEAR_ACCELERATION`。每次按应用的开始/停止按钮生成独立目录；记录指南建议开始后静止五秒再走动。这说明传感通道和记录边界，不能保证每位参与者均执行了静止安排，也没有设备硬件开机日志。[ECCV 原论文](https://openaccess.thecvf.com/content_ECCV_2018/papers/Hang_Yan_RIDI_Robust_IMU_ECCV_2018_paper.pdf) · [Android 通道选择代码](https://github.com/higerra/TangoIMURecorder/blob/master/app/src/main/java/com/example/yanhang/tangoimurecorder/MainActivity.java#L247-L253) · [作者采集应用及文件说明](https://github.com/higerra/TangoIMURecorder#collect-pose-and-imu-data)

作者代码仓库 README 的下载链接指向 `ridi_data_publish_v2.zip`。公开归档长 1,342,906,183 字节，含 2,646 个目录/文件条目。下载器列举所有试次顶层 `acce.txt`、`linacce.txt` 或 `gyro.txt`，得到 94 个试次，每个都包含完整的 `linacce.txt` 与 `gyro.txt`。HTTP Range 读取这两种完整原始文件并用归档自带字段检查解压完整性，数据保存在仓库 `data/RIDI_v2_raw/`。原始 `linacce` 已由 Android 提供去重力信号，本次直接读它；原始含重力通道、定位姿态、轨迹、训练预测及 `processed/data.csv` 均不进入评分。[作者仓库下载说明](https://github.com/higerra/ridi_imu#usage) · [发布压缩包](https://www.dropbox.com/s/9zzaj3h3u4bta23/ridi_data_publish_v2.zip?dl=1) · [归档逐试次字节数](archive_records.csv)

每种通道头部是文件创建日期注释，其后每行依次为纳秒时标和三轴值。读入保留原始行序，两通道使用相同的时间零点，保留它们之间的初始偏移。94 段合计 2,131,178 行线加速度和 2,131,177 行陀螺。每段的中位采样间隔为 4.943848 ms，两通道开始时间差最大为 4.944 ms。所有段内时间戳均严格增加，未出现超过 150 ms 的相邻间隔。两路共同覆盖时长范围 51.421–213.401 秒，52 段够 96 秒，另 42 段太短。[原始时钟盘点](raw_clock_inventory.csv)

原论文称十位参与者，v2 发布目录出现十一个不同的人名前缀。缺少前缀与参与者身份的独立对照时，逐人统计仅能表述为按前缀分组。满足 96 秒的 52 段涉及九个前缀，其中最大一组 15 段。逐台手机序列号未知，接口将设备 ID 保留为空。

在仓库根目录依次运行 `python -B studies/journal96/cohort/download_ridi.py` 和 `python -B studies/journal96/cohort/records.py` 即可准备两路原始数据并重算时钟盘点。评分程序可直接调用 `records()` 读取 94 段，区分因时长未入选的 42 段。输入列 `native_to_si` 始终为 1，仅供评估者建立真值。
