"""Plot the completed, predeclared fixed30 comparison; no pooled-fold scores."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    completion = json.loads((args.results / "completion.json").read_text())
    assert completion["complete"] == 48 and completion["report_written"]
    data = pd.read_csv(args.results / "metrics_by_seed.csv")
    conditions = ["CE", "C1", "scaled_C1", "C01", "posthoc_C1"]
    labels = ["Hard labels", "C = 1", "Scaled C = 1", "C = 0.1", "C = 1\noutput scaling"]
    colors = ["#75808E", "#276FBF", "#D67D21", "#208774", "#8661A8"]
    seeds = sorted(data.seed.unique())
    assert len(seeds) == 3 and set(data.condition) == set(conditions)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), constrained_layout=True)
    for ax, metric, title, ylabel in zip(
            axes, ["f1_percent", "nll"],
            ["Classification: macro-F1", "Probability quality: NLL"],
            ["Macro-F1 (%)  |  higher is better", "NLL  |  lower is better"]):
        matrix = data.pivot(index="seed", columns="condition", values=metric).loc[seeds, conditions]
        for i, seed in enumerate(seeds):
            x = np.arange(len(conditions)) + (i-1)*.11
            ax.plot(x, matrix.loc[seed], color="#CACFD5", linewidth=.7, alpha=.8, zorder=1)
            for j, condition in enumerate(conditions):
                ax.scatter(x[j], matrix.loc[seed, condition], marker=["o", "s", "^"][i],
                           s=35, color=colors[j], zorder=3,
                           label=f"Seed {seed}" if j == 0 else None)
        means = matrix.mean(axis=0)
        ax.scatter(np.arange(5), means, color="#1D2630", marker="_", s=280, linewidths=2.2, zorder=4)
        ax.set_xticks(np.arange(5), labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold", pad=14)
        ax.grid(axis="y", color="#E8EAED", linewidth=.7)
        ax.set_axisbelow(True)
        ax.axvline(3.5, color="#B4BAC1", linestyle="--", linewidth=.8)
        ax.set_xlim(-.5, 4.5)
    axes[0].legend(title="Points: paired seeds", frameon=False, loc="upper left", fontsize=8, title_fontsize=8)
    fig.suptitle("19,258-parameter student | 4 material folds | fixed epoch 30", fontsize=13, fontweight="bold")
    fig.supxlabel("Each point averages four folds; black marks average three seeds. Last condition changes outputs only.", fontsize=9)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.output / f"fixed30_scale_comparison.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
