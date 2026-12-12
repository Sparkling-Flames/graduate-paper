"""Draw the two distinct consequences of using a more similar audio block."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


def run():
    scores = pd.read_csv(HERE / "scores.csv").set_index(["model", "condition"])
    support = pd.read_csv(HERE / "support.csv").set_index("condition")
    bands = pd.read_csv(HERE / "stats_curve/simultaneous_bands.csv").set_index(["effect", "shared_frames"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    fig, (cross, within) = plt.subplots(1, 2, figsize=(10.4, 4.05), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = ("#216b73", "#b75728")
    conditions = ["foreign_far", "foreign_middle", "foreign_near"]
    new = scores.loc["extra8"].loc[conditions]
    for col, label, color in zip(("native_f1", "common_g_f1"), ("Released scale", "Common g"), colors):
        cross.plot(range(3), new[col], marker="o", lw=2.2, color=color, label=label)
    cross.set(xticks=range(3), xticklabels=["Farthest", "Middle", "Closest"], ylim=(35, 51),
              xlim=(-.12, 2.12), ylabel="Macro F1 (%)", xlabel="Acoustic distance rank within the donor recording")
    cross.set_title("Unseen recording, 8-tree model", fontsize=11, pad=12)
    cross.legend(frameon=False, loc="upper left")

    shifts = [f"shift_{s}" for s in (85, 64, 48, 32, 16, 8, 1, 0)]
    x = support.loc[shifts].min_shared_frames.to_numpy()
    for model, label, color in zip(("extra8", "extra128"), ("8 trees", "128 trees"), ("#345593", "#99547c")):
        cell = bands.loc[model].loc[x]
        within.fill_between(x, cell.sim_lo_pp.to_numpy(), cell.sim_hi_pp.to_numpy(), color=color, alpha=.14, lw=0)
        within.plot(x, cell.estimate_pp, marker="o", markersize=4.5, lw=2.2, color=color, label=label)
    within.axhline(0, lw=1, linestyle="--", color="#525c64")
    within.set(xlim=(-2, 86), xticks=(0, 20, 36, 52, 68, 84), ylim=(-4.6, 6),
               xlabel="Frames shared with the training block (out of 84)",
               ylabel="Macro F1 gap (pp)\nReleased scale minus common g")
    within.set_title("Same recording, progressively more shared frames", fontsize=11, pad=12)
    within.legend(frameon=False, loc="upper left")
    for ax in (cross, within):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2e5", linewidth=.7)
    fig.subplots_adjust(left=.075, bottom=.18, right=.985, top=.88, wspace=.33)
    fig.savefig(HERE / "acoustic_reuse.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run()
