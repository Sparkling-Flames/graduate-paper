"""Plot the three primary confirmation results from the archived numeric tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#2171b5", "#d95f02", "#7f8c8d"


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.3),
                           gridspec_kw={"width_ratios": [1.4, 1.05, 1.0]})
    df = pd.read_csv(HERE / "fixed_context/results/supplement_platform_taxonomy.csv")
    df = df[(df.model == "extra128") & (df.taxonomy == "composite15")]
    groups = ["all", "android", "iphone"]
    for shift, metric, color, label in [
        (-.1, "same_referenced_gain", ORANGE, "Reused audio"),
        (.1, "same_unused_gain", BLUE, "Unused audio block"),
    ]:
        part = df[df.metric == metric].set_index("stratum").loc[groups]
        yy = np.arange(3) + shift
        ax[0].errorbar(part.estimate_pp, yy,
                      xerr=np.array([part.estimate_pp - part.low_pp,
                                     part.high_pp - part.estimate_pp]),
                      fmt="o", color=color, capsize=3, label=label)
    ax[0].axvline(0, color="#999999", lw=1, ls="--")
    ax[0].set(yticks=np.arange(3), yticklabels=["All (55 people)",
               "Android (23)", "iPhone (32)"],
              xlim=(-6.4, 4), ylim=(2.5, -.65),
              xlabel="Unified g minus published scale (F1 points)",
              title="A. Ranking depends on the target group")
    ax[0].legend(frameon=False, fontsize=9, loc="upper center")
    ax[0].text(.0, -.22, "128 trees; 15 labels; participant bootstrap intervals.\n"
               "Fixed fitted models and recordings.",
               transform=ax[0].transAxes, fontsize=9, va="top", color="#555555")

    shl = pd.read_csv(HERE / "shl/results/rank_effects.csv")
    shl = shl[shl.wifi_fields == "six"].set_index(["gps_anchor", "wifi_source"])
    values = np.array([[shl.loc[(a, b), "rms_minus_published"]
                        for b in ("same", "other")] for a in ("same", "other")])
    ax[1].imshow(values, cmap="Blues_r", vmin=-3.5, vmax=0, aspect="auto")
    for i, j in np.ndindex(2, 2):
        ax[1].text(j, i, f"{values[i,j]:+.2f}", ha="center", va="center",
                   color="white" if values[i, j] < -2 else "#16334e",
                   fontsize=18, weight="bold")
    ax[1].set(xticks=[0, 1], xticklabels=["Target-side", "Opposite-side"],
              yticks=[0, 1], yticklabels=["Near GPS", "Opposite GPS"],
              xlabel="Training Wi-Fi vector", title="B. SHL: all four RMS gaps stay negative")
    ax[1].tick_params(axis="both", length=0)
    for spine in ax[1].spines.values():
        spine.set_visible(False)
    ax[1].text(0, -.22, "Power-RMS minus published SNR (F1 points).\n"
               "528 target seconds; six Wi-Fi fields; 20 seed means.",
               transform=ax[1].transAxes, fontsize=9, va="top", color="#555555")

    outer = pd.read_csv(HERE / "selection/extrasensory_policy_comparisons.csv")
    row = outer[(outer.policy == "select_other") & (outer.comparison == "common_g")].iloc[0]
    same = outer[(outer.policy == "select_other") & (outer.comparison == "select_same")].iloc[0]
    scores = [same.comparison_f1_pct, row.comparison_f1_pct, row.policy_f1_pct]
    bars = ax[2].bar(np.arange(3), scores, color=[GREY, BLUE, ORANGE], width=.6)
    for b, value in zip(bars, scores):
        ax[2].text(b.get_x()+b.get_width()/2, value+.55, f"{value:.2f}",
                   ha="center", va="bottom", fontsize=12)
    ax[2].set(xticks=np.arange(3), xticklabels=["Same-record\nselection", "Always g",
               "Other-record\nselection"], ylim=(0, 44), ylabel="Outer macro F1 (%)",
              title="C. Simple g nearly matches selection")
    ax[2].text(0, -.22, "Selected minus always g: +0.19 [-0.31, +0.68] pp.\n"
               "50 people; 2,493 windows from third recordings.",
               transform=ax[2].transAxes, fontsize=9, va="top", color="#555555")
    fig.suptitle("Independent confirmation of the journal evidence", x=.5,
                 y=.98, fontsize=16, weight="bold")
    fig.subplots_adjust(left=.095, right=.985, bottom=.27, top=.85, wspace=.43)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"confirmation_results.{suffix}", dpi=180,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
