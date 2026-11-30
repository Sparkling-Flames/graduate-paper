"""Plot the preregistered mixed-queue comparison from the full integer-budget table."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def draw(directory):
    curves = pd.read_csv(directory / "risk_coverage_all_k.csv")
    methods = {"paired_ratio": ("Window-wise ratio", "#12694f"),
               "separate_medians": ("Ratio of medians", "#365db4"),
               "acc_q75": ("Acceleration only", "#b5522c")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, layout="constrained")
    for name, (label, color) in methods.items():
        series = curves[curves.method == name]
        for axis, metric in zip(axes, ["si_wrong", "g_wrong"]):
            axis.plot(series.review, series[metric], color=color, label=label, linewidth=1.8)
    for axis, title in zip(axes, ["Correct SI recordings wrongly enlarged",
                                  "g recordings wrongly left unchanged"]):
        axis.set(title=title, xlabel="Inputs sent for human review", ylabel="Number of automatic errors")
        axis.grid(axis="y", alpha=.2)
        axis.axvline(round(len(series.iloc[1:]) * 4 / 17), color=".4", linestyle=":", linewidth=1)
    axes[0].legend(frameon=False)
    fig.savefig(directory / "risk_coverage.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
