"""Draw the within-recording comparison from the verified macro F1 table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


def draw():
    here = Path(__file__).resolve().parent
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    available = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts]
    if available:
        plt.rcParams["font.sans-serif"] = available + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    data = pd.read_csv(here / "context_gains.csv")
    data = data.query("test_platform == 'all' and training_source == 'same'").set_index("model")
    models = ["extra8", "extra128", "rbf", "rbf_by_platform"]
    data = data.loc[models]
    labels = ["8 棵树", "128 棵树", "SVM · 全局标准化", "SVM · 分平台标准化"]
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    fig.subplots_adjust(left=.24, right=.975, top=.79, bottom=.21)
    fig.text(.05, .93, "复用训练时的音频，两种加速度处理各提高了多少？", fontsize=16, weight="bold")
    for i, (col, label, color) in enumerate([
        ("original_reference_minus_unused_pp", "保留发布尺度", "#365877"),
        ("common_g_reference_minus_unused_pp", "统一为 g", "#b35731"),
    ]):
        y = np.arange(len(data)) + (i - .5) * .30
        bars = ax.barh(y, data[col], height=.24, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xticks(np.arange(0, 36, 5))
    ax.set_xlim(0, 37)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce1e5", linewidth=.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.00))
    ax.set_xlabel("训练见过的音频块减去同次录制未见块，宏 F1 百分点", labelpad=6)
    fig.text(.05, .025, "ExtraSensory，55 人、1,236 个四秒窗。各处理分别固定模型、测试动作和标签。", fontsize=9, color="#454b52")
    fig.savefig(here / "audio_gains.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
