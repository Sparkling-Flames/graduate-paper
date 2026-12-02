# Windows HAR 运行环境

共享解释器为 `D:\Envs\pytorch-gpu\Scripts\python.exe`，项目的 `.venv` 通过目录联接指向它。Python 3.11.7、PyTorch 2.7.1+cu126 和 PyAV 16.1.0 已在本项目验证。RTX 4060 对 8 个真实 UCI 训练窗执行轻量学生前向计算，GPU 与 CPU 输出最大绝对差为 6.86×10⁻⁷。

## 从仓库根目录运行

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
& $py experiments/uci_feature_kd/holdout.py teacher --device cuda
& $py experiments/uci_feature_kd/holdout.py kd_ce --device cuda --seed 20261121
```

换人实验的 `--device auto` 在有 CUDA 时使用 GPU。可用 `--device cpu` 复现 CPU 路径。CUDA 和 CPU 分别写入 `holdout_results_cuda`、`holdout_results`，同后端已完成的训练会复用。评价指标统一在 CPU 计算。其他历史脚本按其原实验配置运行；PyTorch CUDA 版也可以运行 CPU 张量。UCI 的 CPU 延迟测量保留原设备口径。

实验文档中写作 `python` 的地方都可换为 `& $py`。在 IDE 中直接选择该解释器。若需在 PowerShell 当前窗口使用 `python`，先执行 `.\.venv\Scripts\Activate.ps1`。

共享环境已包含视频解码依赖。复现实验可直接使用上面的解释器。[项目依赖](../requirements-har.txt)
