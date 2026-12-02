# #112 · 从 UCI HAR 训练到正式评价

本轮从头训练的十个模型及其官方测试结果已归档。[正式结果与逐人分析](正式测试结果.md)

问题是同一名轻量学生在未参加训练的人身上能否从教师的软标签中获益。依次比较硬标签（CE）、均匀标签平滑（LS）和经典蒸馏（KD）。模型只沿时间轴卷积，教师 12,166 个参数，学生 1,126 个。[固定配置、人员和评价口径](protocol.md)

## 阅读顺序

1. 在 [run.py](run.py) 看 `read_split` 和 `normalized`。一行数据表示某人的一个窗口，九个通道各有 128 个时间点。只有训练人员会参与拟合标准化参数。
2. 沿 `fit` 查看一次反向传播、一次人员独立的验证和一次权重选择。模型及损失来自[原先导实现](../../studies/har_cnn_20261126/research/round5/cnn_experiments/run_cnn.py)。KD 从已经冻结的教师取得对应训练窗口的六个分数。
3. 从 [freeze.json](results/freeze.json) 任选一个学生，用同名目录里的 `curves.csv` 找出选中的轮次。再将 [逐种子结果](results/overall.csv) 与 [配对差值](results/paired.csv) 对照，解释为什么要给同一个学生提供三种监督。

## 复现

从仓库根目录运行。使用 Python 3.11、CPU 版 PyTorch 2.7.1、NumPy 与 pandas，将 [UCI HAR 双层 ZIP](../../data/README.md) 放在 `data/UCI-HAR.zip`。保留仓库中 Round 3 的训练缓存及 Round 5 的批次顺序。下面命令将一次独立重训放在新的输出目录，已有论文数据可以直接阅读。

```powershell
$experiment = 'experiments/uci_kd_thesis'
$output = "$experiment/reproduction"
python "$experiment/run.py" train --out $output
python "$experiment/run.py" test --out $output
python "$experiment/run.py" benchmark --out $output
python "$experiment/summarize.py" --out $output
```

本机直接使用仓库根目录的 `.\.venv\Scripts\python.exe` 执行上面四行，或激活该环境后运行 `python`。原始正式训练与延迟基准使用 CPU；本脚本在 CUDA 版 PyTorch 中也按原有 CPU 协议运行。[Windows 环境说明](../../docs/HAR环境.md)

训练阶段可从同一输出目录续跑，已完整保存的模型会复用，中途停止的单个模型从其固定初值重新训练。正式结果的冻结时间、测试时间、机器和计时边界分别见 [冻结清单](results/freeze.json)、[测试记录](results/first_test.json)、[计时环境](results/benchmark.json) 和[协议](protocol.md)。
