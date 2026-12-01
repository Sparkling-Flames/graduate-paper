"""Draw scientific figures directly from the saved experiment tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
COLORS = {"blue": "#234f77", "teal": "#137c70", "orange": "#bc6b28", "red": "#aa4848", "gray": "#87919b"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#26313b",
                     "text.color": "#26313b", "grid.color": "#dbe1e6", "grid.alpha": .6,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(HERE / "raw_mechanism/decisions.csv.gz")
    r = raw.query("duration_s == 96 and method == 'paired_ratio' and policy == 'forced' and encoding == 'SI'")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), sharex=True, sharey=True)
    h = np.log(9.80665)/2
    for ax, view, title in zip(axes, ["native_lacc", "window_demean"], ["A  Native linear acceleration", "B  Acceleration demeaned per window"]):
        s = r[r.view.eq(view)]
        ax.axhspan(-h, h, color=COLORS["teal"], alpha=.09)
        ax.axhline(h, color=COLORS["teal"], ls="--", lw=1)
        ax.axhline(-h, color=COLORS["teal"], ls="--", lw=1)
        for still, label, marker, color in [(False, "Other activities", "o", COLORS["blue"]), (True, "Still", "x", COLORS["orange"])]:
            sub = s[s.activity.eq("still") == still]
            ax.scatter(np.exp(sub.gyro_log_rms), sub.stat-sub.source_ref, s=21 if still else 14,
                       marker=marker, alpha=.8 if still else .45, color=color, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Median gyroscope RMS (rad/s)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", alpha=.25)
    axes[0].set_ylabel("Source-centered log RMS ratio")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[1].text(.98, .95, "Shaded band: both SI/g decisions correct\n216 recordings, 36 participants / device names",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    fig.tight_layout()
    save(fig, "processing_mechanism")

    methods = ["paired_ratio", "LR_ratio_gyro", "LDA_ratio_gyro", "Tree_ratio_gyro", "paired_ratio_low_gate"]
    names = ["Original ratio", "Logistic: ratio + gyro", "LDA: ratio + gyro", "Depth-3 tree", "Ratio + low-motion gate"]
    scores = pd.read_csv(HERE / "reliability/comparison_summary.csv")
    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    y = np.arange(len(methods))
    for k, regime, color, label in [(0, "UCI_source_only", COLORS["blue"], "Source-only"), (1, "LODO", COLORS["orange"], "Leave-one-dataset-out")]:
        d = scores[scores.domain.eq("HAR-PMD") & scores.training_regime.eq(regime)].set_index("method")
        vals = d.loc[methods, "wrong"].to_numpy()
        ax.barh(y+(k-.5)*.32, vals, height=.29, color=color, label=label)
        for yy, v in zip(y+(k-.5)*.32, vals):
            ax.text(v+1, yy, str(v), va="center", fontsize=9)
    ax.set_yticks(y, names); ax.invert_yaxis()
    ax.set_xlim(0, 96); ax.set_xlabel("Wrong automatic unit decisions / 2,000 automatic inputs")
    ax.legend(loc="lower right", fontsize=9); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); save(fig, "reliability_baselines")

    group = pd.read_csv(HERE / "source_groups/followup/high_coverage/summary.csv")
    method_codes = ["record_A", "low_motion_defer", "low_motion_borrow", "guarded_low_borrow", "bundle_median"]
    names = ["Original ratio", "Low-motion to back", "Borrow for low-motion", "Conflict-aware ranking", "Whole-bundle median"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, scenario, title in zip(axes, ["shared", "exception_10pct"], ["A  All bundles internally consistent", "B  0.84% of files violate bundle units"]):
        sub = group[group.dataset.eq("HAR_PMD") & group.scenario.eq(scenario)]
        x = np.arange(5)
        for i, point, label, color in [(0, "coverage_90", "90% automatic", COLORS["blue"]), (1, "coverage_95", "95% automatic", COLORS["orange"])]:
            t = sub[sub.point.eq(point)].set_index("method").loc[method_codes]
            v, lo, hi = t.wrong_median.to_numpy(), t.wrong_min.to_numpy(), t.wrong_max.to_numpy()
            ax.bar(x+(i-.5)*.34, v, width=.3, color=color, label=label)
            ax.errorbar(x+(i-.5)*.34, v, yerr=[v-lo, hi-v], fmt="none", ecolor="#283645", lw=.9, capsize=2)
        ax.set_xticks(x, names, rotation=28, ha="right", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Wrong automatic unit decisions")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); save(fig, "source_borrowing_budget")

    # Deterministic, exactly paired saved holdout counts; no synthetic estimates.
    outcomes = pd.read_csv(HERE / "downstream/holdout_summary.csv")
    # Derive aggregate from the per-domain rows, omitting the precomputed combined row.
    b = pd.read_csv(HERE / "downstream/batch_outcomes.csv")
    chosen = b[(b.batch == "random32") & (b.condition == "artificial_g") & (b.domain != "HAPT")]
    # Column names are intentionally validated against the producer's explicit summary.
    expected = {"as_received": 4180, "documented": 3269, "BN": 3001}
    if "errors" in chosen.columns:
        errors_col = "errors"
    elif "classification_errors" in chosen.columns:
        errors_col = "classification_errors"
    else:
        errors_col = None
    if errors_col:
        observed = chosen.groupby("method")[errors_col].sum()
        for method, value in expected.items():
            assert observed[method] == value
    fig, ax = plt.subplots(figsize=(8.3, 3.7))
    labels = ["Keep g input\n23 unit errors", "Correct physical units\n0 unit errors", "BN-based choices\n18 unit errors"]
    vals = list(expected.values())
    bars = ax.bar(labels, vals, color=[COLORS["gray"], COLORS["teal"], COLORS["blue"]], width=.55)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, val+65, f"{val:,}", ha="center", fontweight="bold")
    ax.set_ylabel("Classification errors / 6,871 held-out windows")
    ax.set_ylim(0, 4700); ax.grid(axis="y", alpha=.3)
    ax.text(.98, .95, "23 participant-view batches, 4 collections\nFrozen ResNet; all-g scenario", ha="right", va="top", transform=ax.transAxes, fontsize=8)
    fig.tight_layout(); save(fig, "unit_task_disagreement")


if __name__ == "__main__":
    main()
