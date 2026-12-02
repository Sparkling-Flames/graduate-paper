"""Draw the two matched controls from aggregate scores (no participant inputs)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (curve, support) = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    df = pd.read_csv(ROOT / "exposure_curve_20261202" / "summary.csv")
    x = 100 * df.pairs_exposed / 322
    curve.plot(x, df.gain_pp, "o-", color="#266489", lw=2, zorder=3)
    curve.vlines(x, df.order_min_pp, df.order_max_pp, color="#266489", lw=3)
    for pct, gain in zip(x, df.gain_pp):
        curve.annotate(f"{gain:+.2f}", (pct, gain), xytext=(0, 9),
                       textcoords="offset points", ha="center", fontsize=9)
    curve.axhline(0, lw=1, color="#787878", ls="--")
    curve.set(xlim=(-7, 106), ylim=(-4.3, 3.1), xticks=[0, 25, 50, 75, 100],
              xlabel="Test windows whose recording occurs in training (%)",
              ylabel="Macro F1 gain from conversion to g (pp)")
    curve.set_title("a   Changing the share of exposed recordings", loc="left", fontsize=11, weight="bold")

    data = pd.read_csv(ROOT / "audio_windows_20261202" / "cells.csv")
    data = data.groupby(["recipe", "condition"]).gain_pp.mean()
    x = np.arange(2)
    for color, offset, split, label in (("#91612E", -.16, "same", "Same recording in training"),
                                        ("#25788A", .16, "other", "Different recording in training")):
        values = [data.at[(t, split)] for t in ("repeat", "separate")]
        bars = support.bar(x + offset, values, .30, color=color, label=label)
        support.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=3, fontsize=9)
    support.axhline(0, lw=1, color="#787878", ls="--")
    support.set(xticks=x, xticklabels=["Repeat one block", "Separate blocks"],
                ylim=(-5.3, 6.4), ylabel="Macro F1 gain from conversion to g (pp)",
                xlabel="84 audio frames per summary")
    support.set_title("b   Changing which audio frames each window uses", loc="left",
                      fontsize=11, weight="bold")
    support.legend(loc="upper center", fontsize=8.7, frameon=False, ncol=2,
                   handlelength=1, columnspacing=.8)
    fig.savefig(HERE / "recording_context.png", dpi=190)
    fig.savefig(HERE / "recording_context.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
