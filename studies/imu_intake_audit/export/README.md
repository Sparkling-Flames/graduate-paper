# 实际导出文件的字段与单位

两个独立发布的加速度列名称相似，单位恰好相反。Three Positions 给出 motionUserAccelerationX/Y/Z 和定义，发布包没有注明其单位。全文件中还能用总加速度和重力核对。MoveSmart 的 userAccelerationX/Y/Z 以 g 发布，在数据论文能查到。两者有真实单位差异，来自两项独立采集研究。[手机发布物](https://github.com/AZI350/Smartphone-IMU-Three-Positions-Dataset/tree/348768b8034ccd7d01d696cd62cc1d673a34a186) · [手表数据论文](https://doi.org/10.1038/s41597-026-07183-6)

## 逐文件的独立旁证

手机仓库的说明写明时间列是毫秒，对运动加速度、重力与角速度只列物理量名。固定提交内逐一核实 646 份 trial CSV，属于 36 个匿名参与者目录、8 种活动，另有 1 张汇总 CSV。README 给出 696 份，本次以实际文件数为准。每份文件的重力列模长中位数都在 9.7699–9.8077 内。由于导出器可能只换算某个字段，进一步检查“原始总加速度 ≈ 重力 + 用户加速度”。对每个文件用相同的可用时间、同一组三轴和 ±150 ms 对齐范围，分别试用户加速度乘 1、9.80665、1/9.80665。472 份在原尺度下的三轴均方根残差至多为次佳的一半，从独立通道获得用户加速度 SI 的旁证。另 174 份仍待定。将分离比由 2 改为 1.5 或 3，相应支持数为 517 或 274；这个界线由本项目选择。该物理闭合核对本身使用了全文件、总加速度与重力，用作六轴开场预测的外部证据。[各文件证据与时长](native_inventory.csv) · [公开字段说明](https://github.com/AZI350/Smartphone-IMU-Three-Positions-Dataset/blob/348768b8034ccd7d01d696cd62cc1d673a34a186/README.md)

MoveSmart 的公开清单有 492 个试验，10 名参与者、5 类动作，其中 461 次有腕表、451 次有腰部设备。按清单与正式数据压缩包精确匹配到 460+451=911 个设备流，另一个腕表条目在包中找不到对应路径或 UUID。固定存档 Dataset.zip 中没有 data_dictionary.json 或文字版单位清单；数据论文明确给出 userAcceleration 的 g 与 rotationRate 的 rad/s，911 个文件中的独立重力列模长中位数均在 0.9999998–1.0000003。对有论文出处的这批记录，查一份说明即可决定换算方向。取数只处理公开清单匹配到的 IMU 表，排除包中其余试验，不上传原始信号、绝对时间和人员路径。[正式压缩包](https://zenodo.org/records/17376717) · [492 项清单](https://github.com/ParvinGhaffarzadeh/Apple-Watches-and-Force-Plate-dataset/blob/406a9f0552dd7ef1261d961e48a3a06b43f1fcff/trial_manifest.csv)

AirPods Pro 2 另有一个作者注明实际设备采集的摇头样例。JSONL 中记录了 device 来源、580 个样本，重力模长中位数为 1，作者的格式说明直接给出 g 与 rad/s。设备时钟跨度 11.579 秒，达不到 12 秒或预定的 24、96 秒。此前 GitHub 用文件名查找 HeadphoneMotion.csv 未返回可用公开结果。[固定耳机样例与说明](https://github.com/changtimwu/airpod-pose-estimate/tree/c5b0cea06e2385cc014d4664f999863febaa04e4)

## 同一规则在哪些录制上可用

手机所有记录都短于连续 24 秒（最长 19.934 秒）。手表 911 条中，1 条达到 24 秒，0 条达到 96 秒。该 24 秒手表记录四种方法均判对。12 秒是看到首个手机文件时长后添加的补充分析，沿用既有 BROAD 的最短时长。未补齐、拼接、造 g 或 SI 副本。全部波形方法只读最早合格区间的用户加速度和角速度。

| 公开原生输入，12 秒 | 具备 12 秒 | 有独立加速度单位依据 | 强制逐份判断错误，单路树 / 原比值 / 去均值 / 双路树 |
|---|---:|---:|---|
| Three Positions，手机 SI 旁证 | 463 | 341 | 26 / 6 / 6 / 2，均为 SI 误放大 |
| MoveSmart，手表原生 g | 13 | 13 | 6 / 0 / 0 / 0，均为收到 g 后漏转 |

手机 341 个可裁决样本上，原比值和去均值的 6 个错误是相同文件。其余 122 个文件的六轴输出有保存，但没有强单位依据，无法核算正确率。选择性工作点先对全部 463 个文件排序，各法自动处理 354 个，再核对其中有独立依据的文件。单路树为 6 错/288 个已知，66 未知；原比值 0/278，76 未知；去均值 0/281，73 未知；双路树 0/287，67 未知。手表 13 个自动处理 10 个时，单路树漏转 5 次，另三法均为零。已裁决分母、未知分母和方向错误数需一同解读。两份研究没有自然混转的同一批文件，也没有历史事故或人工分钟真值。[逐文件预测](native_predictions.csv) · [同预算分母与方向错误](native_scores.csv)

手机 README 也未注明角速率单位。事后用重力方向随时间的三轴变化，核对角速率向量叉积预测。采用原尺度（rad/s）且胜过其他尺度与“无旋转”预测的共有 347/646 份，其中 269 份同时有加速度 SI 旁证。限制在有完整 12 秒且两种单位均有旁证的 165 份上，单路树、原比值、去均值和双路树分别误放大 11、6、6、1 份。较苛刻的六轴核对仍呈现同一方向。此项旁证的分离比和无旋转对照为事后敏感性分析。

## 单路与双路的逐文件变化

沿固定提交中 trial 路径的字典序恢复匿名参与者分组，并逐行核对序号和活动。加速度和角速度均有物理旁证的 165 段来自 32 人。双路树纠正单路树的全部 11 份错误，同时把 1 份原本正确的文件误判。11 份纠正分布在 9 人，单人最多 2 份。按每人错误总数比较，9 人改善、23 人持平。只要求加速度 SI 证据的 341 段来自 34 人，双路树纠正 25 份、新增 1 份，两树共同误判 1 份。纠正分布在 16 人，单人最多 4 份。16 人改善、18 人持平。两种分母的新增错误各涉及 1 人、1 份，两个队列相互嵌套。[匿名配对汇总](paired_people.csv) · [配对程序](paired_people.py)

配对程序只需原仓库固定提交的文件树。使用下面的 PowerShell 命令生成每行一条路径的清单，并在本目录下运行程序。程序核对全部 646 份录制的顺序和活动后写出无参与者标识的两行汇总。

~~~powershell
gh api 'repos/AZI350/Smartphone-IMU-Three-Positions-Dataset/git/trees/348768b8034ccd7d01d696cd62cc1d673a34a186?recursive=1' --jq '.tree[] | select(.type == "blob") | .path' | Set-Content -Encoding UTF8 tree.txt
python paired_people.py tree.txt
~~~

## 复算

下载下列三个固定版本输入文件、公开试验清单，并备齐期刊线已用的 data/DAGHAR_standardized_v2.zip。分别传给 audit.py 的 --phone、--airpods、--watches、--manifest，--data 指向含 UCI 源训练归档的 data 目录。脚本不写回下载物，产出清单只保留按固定版本排序的文件序号与活动/佩戴位置，不发布原始个人路径或时钟。[手机 ZIP](https://codeload.github.com/AZI350/Smartphone-IMU-Three-Positions-Dataset/zip/348768b8034ccd7d01d696cd62cc1d673a34a186) · [耳机 JSONL](https://raw.githubusercontent.com/changtimwu/airpod-pose-estimate/c5b0cea06e2385cc014d4664f999863febaa04e4/data/samples/head-shake.jsonl) · [手表 ZIP](https://zenodo.org/records/17376717/files/Dataset.zip?download=1) · [清单 CSV](https://raw.githubusercontent.com/ParvinGhaffarzadeh/Apple-Watches-and-Force-Plate-dataset/406a9f0552dd7ef1261d961e48a3a06b43f1fcff/trial_manifest.csv) · [方案与事后补充说明](protocol.md) · [复算程序](audit.py)
