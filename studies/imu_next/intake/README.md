# 五部位平均导出的真实文件接入验证

这条公开复用链没有给波形规则留下额外文件。派生项目把 Shoaib 等人的五部手机原始记录逐轴取平均，发布每人一个 CSV。十个导出文件的表头都写了线性加速度与角速度的方向，均未标单位。读者沿仓库随附的原始说明、处理代码和采集平台的单位定义，可以将十份线性加速度全部判为 m/s²。逐值重算支持全部十个决定。

| 合格文件 | 来源直接或可追溯判定 | 来源剩余 | 波形新增正确 | 错将 SI 放大 | 最终待查 |
|---:|---:|---:|---:|---:|---:|
| 10 | 10 | 0 | 0 | 0 | 0 |

十个文件来自同一发布链，均为 SI，无法估计真实 g 文件的漏换算风险。来源规则在有证据的文件上给出决定，波形规则在这批文件上没有调用；波形环节的条件错误率没有分母。项目还发布了十份特征 CSV，源数据包含十份对应原始 CSV，两者均未计入派生波形分母。

## 单位如何核对

1. 采集资料指向 Samsung Galaxy SII、Android、原生线性加速度、陀螺仪和五个佩戴位置。同包原始说明解释了 A、L、G 各三列的传感器语义。Android 对线性加速度与角速度分别定义为 m/s² 和 rad/s。[研究组的发布页](https://www.utwente.nl/en/eemcs/ps/research/dataset/) · [采集论文](https://doi.org/10.3390/s140610146) · [Android 传感器定义](https://developer.android.com/develop/sensors-and-location/sensors/sensors_motion)
2. 在派生项目中逐人核对六个均值公式。用同包每人的原始五部位数据重新计算，10 × 63,000 行、每行六轴，共 3,780,000 个数值，最大绝对差为 1.78 × 10⁻¹⁵。10 份表均通过原始行号和动作序列核对，其中第八人的原始上楼标签存在一个固定拼写差异。这里验证的是五个部位的逐轴平均导出。[锁定版本及文件](https://github.com/Koyel1234/Human-Activity-Recognition/tree/dd3dac5af61c1109c23efdebf82ec2b210ad05ec) · [派生代码](https://github.com/Koyel1234/Human-Activity-Recognition/blob/dd3dac5af61c1109c23efdebf82ec2b210ad05ec/raw_to_window_making.ipynb)
3. 在原始数据里保留五部手机各自的坐标系，以含重力加速度作独立通道参照。静坐、站立时，总加速度模长的逐人中位数为 9.81–9.89。五类运动中，总加速度减去线性加速度，所得模长与标准重力 9.80665 的绝对差，逐人中位数为 0.000043–0.000049 m/s²。假设原始线性加速度为 g 并乘 9.80665，该差距升至 22.06–30.49 m/s²。该检查佐证原始及派生数据采用 SI。Android 的线性加速度本身由传感器融合得到，误差很小不能解读为外部仪器精度。

## 对期刊结论的影响

这次负结果的价值在于验证了比较基线。有完整来源和处理配方时，字段缺单位也能全部正确接入。拿掉 README 再比较波形，会把实际不存在的增量写进结果。保留这条实物对照；论文中波形方法的真实收益须来自来源无法定夺、另有可验证真值的文件。

## 复算

从 [固定版本归档](https://codeload.github.com/Koyel1234/Human-Activity-Recognition/zip/dd3dac5af61c1109c23efdebf82ec2b210ad05ec) 下载 ZIP。无需解压。使用 Python、NumPy、pandas 运行下列命令，会更新同目录的逐文件表。

```sh
python audit.py path/to/Shoaib_Koyel_dd3dac5.zip
```

[评分前协议](protocol.md) · [核验脚本](audit.py) · [逐文件结果](file_audit.csv)
