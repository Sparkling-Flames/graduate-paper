# CMU-MMAC 同步映射的独立审查

2026-12-02。审查时未查看任何 CMU 分类结果；这里只检查数据、标注、时间戳及官方加载器。结论是：**新版标注偏移不能直接索引发布的 STime；可对元数据一致的 12 人按视频裁剪前缀还原到完整帧索引，S18 必须在评分前排除。** 仍需把 1–3 帧的版本/端点差异当作同步敏感性，而不能宣称已复核每帧内容。

## 已核对的原始依据

1. [官方标注页](https://www.cs.cmu.edu/~espriggs/cmu-mmac/annotations/) 明确区分 2012 年 11 月更新后的当前视频偏移与旧版视频偏移，并说明标签相对于佩戴相机；`labels.dat` 首行第一个动作的起始帧为 1，所对应的是该表的 starting frame。
2. [Howtoloaddata.pdf](http://kitchen.cs.cmu.edu/Tools/Howtoloaddata.pdf) 的 `getCamTimeStamp` 说明，`num1stFrame` 需要修正由视频导出、从 1 编号的图片；`numlastFrame` 用于视频少于时间戳行数的情形。**官方文档明确容许视频经过截取，而 STime 仍保留完整行数。**
3. 官方 [AllSignalsDemo.zip](http://kitchen.cs.cmu.edu/Tools/AllSignalsDemo.zip) 内 `getCamTimeStamp.m` 先读取完整 `STime<camera>-time-synch.txt`，再用 `StartTS<camera>-time.txt` 给定的起止帧取子区间。本次视频包中没有该 StartTS 文件，因此不能调用加载器的缺省首帧 1 就把当前 AVI 当作完整 STime。
4. 本次 13 份佩戴相机 STime 的帧号都从 1 连续到文件行数，无跳号。S18 的短文件不能解释为帧号中间跳过了某些值。
5. 由 AVI 的 `avih` 头读取总帧数，并与视频名中的数字后缀和 STime 行数比较，12 人恰有 `AVI 总帧数 + 后缀数字 = STime 行数`。另一次独立 HTTP Range 请求已重新读取全部 13 人的 AVI 头，逐字段与主代理 JSON 完全一致；并非仅重复转述主代理的 JSON。完整逐人头部记录见 [video_header_check.json](video_header_check.json)，可用 [verify_sync.py](verify_sync.py) 重新进行有界 HTTP Range 读取，不下载完整视频。

## 逐人核对

| 人 | AVI 总帧数 | 文件名后缀 K | STime 行数 | 总帧数 + K 是否一致 | 新偏移 + K − 旧偏移 |
|---|---:|---:|---:|---|---:|
| S07 | 11370 | 1431 | 12801 | 是 | +3 |
| S08 | 9847 | 935 | 10782 | 是 | +3 |
| S09 | 14026 | 1653 | 15679 | 是 | +2 |
| S12 | 15726 | 1306 | 17032 | 是 | −1 |
| S13 | 20510 | 631 | 21141 | 是 | +2 |
| S14 | 12173 | 1526 | 13699 | 是 | +2 |
| S16 | 12536 | 1431 | 13967 | 是 | +3 |
| S17 | 14977 | 1231 | 16208 | 是 | +3 |
| S18 | 13440 | 885 | 12219 | **否，少 2106** | +3 |
| S19 | 15755 | 848 | 16603 | 是 | +2 |
| S20 | 10921 | 236 | 11157 | 是 | +3 |
| S22 | 17703 | 921 | 18624 | 是 | +3 |
| S24 | 12806 | 483 | 13289 | 是 | +2 |

对纳入的 12 人，先定义 `K = STime 行数 − AVI 总帧数` 为裁去前缀的长度，再核验它与文件名后缀一致；本协议不把后缀直接解释为 1 基的 num1stFrame。当前 AVI 第 1 帧因此对应完整 STime 第 `K+1` 帧。这与 12 人的帧数恒等式和官方加载器文档一致；将导出工具的文件名后缀解释为首帧编号而不是跳过帧数，仍可能带来 1 帧约定差异。旧、新标注偏移还存在 −1 至 +3 帧的差异，不应为了某个模型分数选择偏移表。采用新版偏移与 K 的相加映射，在整个分析中统一，并预先同时评价 ±3 帧（约 ±0.10 秒）边界平移。也可把旧版偏移单列为固定对照。

对标注中的第 n 帧，若当前 AVI 的官方 starting frame 为 c，按“裁去 K 帧”约定，对应 STime 的 1 基编号为 `K + c + n - 1`，Python 的 0 基索引为 `K + c + n - 2`。动作终点按闭区间或下一帧边界处理，应在代码中明确；同样计入 1 帧量级的敏感性。

### S18 为什么不能只换用新版偏移强行保留

旧表末帧 12970 超过 STime 的 12219 行；新表末帧 12088 看似不超范围，但这是当前 AVI 的帧号，未加文件名后缀 885。对其直接索引 STime 会把约 29.5 秒的裁剪前缀混入错位。且该人的 AVI 总帧数比 STime 本身还多，无法套用其他 12 人都满足的映射。因此应在任何分类成绩之前排除，不能用“新索引未越界”作为正确同步的证据。当前材料不足以确定差异来自时间戳截短还是版本混配。

## IMU 文件名的补充检查

`getIMUData.m` 优先读取 `-time-synch.txt`，若没有该版本，明确允许读取 `-time.txt`。`offsetRemover.m` 仅在该类 IMU 的 offset 不等于 0 时写出新的 `-synch.txt`。这说明早期文件没有 synch 后缀不必然代表未同步；不能仅凭后缀删除 S07 等人。另一方面，没有 offsets.txt 或同步触发的逐帧检验，也不能仅凭后缀保证残余延迟为零。

对外部复现应报告这一操作性时间映射及边界敏感性；未知的常数同步误差、动作边界标注误差和实际跨设备延迟不是一回事。不得用分类分数反向选择映射。

## 参考

Ekaterina H. Spriggs, Fernando De la Torre Frade, Martial Hebert. 2009. **Temporal Segmentation and Activity Classification from First-person Sensing.** *IEEE Workshop on Egocentric Vision, CVPR 2009.* [官方标注与论文入口](https://www.cs.cmu.edu/~espriggs/cmu-mmac/annotations/)。版本偏移、加载器行为与本次帧数核验来自上述官方数据资料，不是从论文摘要推断。
