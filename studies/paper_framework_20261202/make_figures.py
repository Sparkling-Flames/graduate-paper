"""Rebuild paper-planning figures directly from committed evidence tables.

These are descriptive figures for the audited experiments, not a new evaluation.
Run from any directory: python studies/paper_framework_20261202/make_figures.py
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})

source_paths = {
    "source_ratios": REPO / "studies/imu_intake_audit/extrasensory/raw_evidence.csv",
    "paired_scores": REPO / "studies/imu_next/review_20261202/paired_scores.csv",
    "paired_intervals": REPO / "studies/imu_next/review_20261202/participant_intervals.csv",
    "acc_only_scores": HERE / "unit_control/scores.csv",
    "acc_only_intervals": HERE / "unit_control/participant_intervals.csv",
}
ratios = pd.read_csv(source_paths["source_ratios"])
ratios = ratios.loc[ratios.selection.eq("opening")].copy()
assert len(ratios) == 60 and ratios.person_order.nunique() == 60
assert ratios.platform.value_counts().to_dict() == {"iphone": 34, "android": 26}

fig, ax = plt.subplots(figsize=(9.4, 3.8), constrained_layout=True)
for platform, label, color, marker in [
    ("iphone", "iPhone (34 recordings)", "#374151", "o"),
    ("android", "Android (26 recordings)", "#157A9C", "s"),
]:
    part = ratios.loc[ratios.platform.eq(platform)]
    ax.scatter(part.person_order, part.raw_over_published, s=36,
               color=color, marker=marker, label=label, zorder=3)
for value in [1.0, 9.80665]:
    ax.axhline(value, color="#B7C2CC", lw=1, ls="--", zorder=1)
ax.set(xlim=(0, 61), ylim=(0, 11.7), xlabel="Participant index (one opening recording each)",
       ylabel="Raw / official magnitude mean", yticks=[0, 1, 5, 9.80665],
       yticklabels=["0", "1", "5", "9.80665"])
ax.set_title("ExtraSensory: raw measurements and official features use different conventions",
             loc="left", fontsize=12, pad=13)
ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.58), ncol=2)
ax.grid(axis="x", color="#EBEFF2", lw=0.7)
fig.savefig(FIGURES / "release_scale.png", dpi=180)
fig.savefig(FIGURES / "release_scale.svg")
plt.close(fig)

scores = pd.read_csv(source_paths["paired_scores"])
conditions = ["sibling", "other_record"]
methods = ["full_native", "full_common_g", "full_rms"]
pair = scores.loc[scores.split.isin(conditions) & scores.method.isin(methods)]
assert pair.windows.eq(1288).all() and pair.people.eq(56).all()
assert pair.groupby(["split", "method"]).size().eq(20).all()
assert not pair.duplicated(["split", "method", "seed"]).any()
means = pair.groupby(["split", "method"]).macro_f1.mean().unstack()
intervals = pd.read_csv(source_paths["paired_intervals"])
gain = (means.full_common_g - means.full_native).reindex(conditions) * 100
bands = intervals.loc[
    intervals.split.isin(conditions)
    & intervals.contrast.eq("full_common_g_minus_full_native")
].set_index("split").reindex(conditions)

fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.8), gridspec_kw={"width_ratios": [1.3, 1]},
                         constrained_layout=True)
names = ["Same recording", "Other recording\n(same person and label)"]
x = np.arange(2)
for k, (method, label, color) in enumerate([
    ("full_native", "Original units", "#777F88"),
    ("full_common_g", "Common g", "#157A9C"),
    ("full_rms", "Window RMS", "#69A789"),
]):
    values = means[method].reindex(conditions).to_numpy() * 100
    bars = axes[0].bar(x + (k - 1) * .23, values, .23, label=label, color=color)
    axes[0].bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=8.5, padding=3)
axes[0].set(xticks=x, xticklabels=names, ylim=(0, 108), ylabel="Macro F1 (%)")
axes[0].set_title("A  Full multimodal pipeline (119 features)", loc="left", fontsize=12)
axes[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .80), fontsize=8.5)
axes[0].grid(axis="y", color="#EBEFF2", zorder=0)
axes[0].set_axisbelow(True)
ys = np.array([3, 2])
err = np.vstack([gain.to_numpy() - bands.low.to_numpy() * 100,
                 bands.high.to_numpy() * 100 - gain.to_numpy()])
axes[1].axvline(0, color="#66717D", lw=1)
axes[1].errorbar(gain, ys, xerr=err, fmt="o", color="#157A9C", capsize=5, markersize=7)
for v, y in zip(gain, ys):
    axes[1].annotate(f"{v:+.2f} pp", (v, y), xytext=(0, 15), textcoords="offset points",
                     ha="center", fontsize=11)
acc_scores = pd.read_csv(source_paths["acc_only_scores"])
acc_means = acc_scores.groupby(["condition", "method"]).macro_f1.mean().unstack()
acc_gain = (acc_means.common_g - acc_means.native).reindex(conditions) * 100
acc_intervals = pd.read_csv(source_paths["acc_only_intervals"])
acc_bands = acc_intervals.loc[
    acc_intervals.condition.isin(conditions)
    & acc_intervals.comparison.eq("common_g_minus_native")
].set_index("condition").reindex(conditions)
acc_err = np.vstack([acc_gain.to_numpy() - acc_bands.low.to_numpy() * 100,
                     acc_bands.high.to_numpy() * 100 - acc_gain.to_numpy()])
axes[1].errorbar(acc_gain, [1, 0], xerr=acc_err, fmt="s", color="#B65A33", capsize=5, markersize=6)
for v, y in zip(acc_gain, [1, 0]):
    axes[1].annotate(f"{v:+.2f} pp", (v, y), xytext=(0, 14), textcoords="offset points",
                     ha="center", fontsize=10)
axes[1].axhline(1.5, color="#D5DDE3", lw=1)
axes[1].set(yticks=[3, 2, 1, 0],
            yticklabels=["Full: same recording", "Full: other recording",
                         "Acc only: same recording", "Acc only: other recording"],
            ylim=(-.6, 3.7), xlim=(-5.2, 4.1),
            xlabel="Common g minus original units (pp)")
axes[1].set_title("B  No reversal in the acc-only control", loc="left", fontsize=12)
axes[1].grid(axis="x", color="#EBEFF2")
fig.savefig(FIGURES / "evaluation_reversal.png", dpi=180)
fig.savefig(FIGURES / "evaluation_reversal.svg")
plt.close(fig)

wide = pair.pivot(index=["seed", "split"], columns="method", values="macro_f1")
seed_gain = (wide.full_common_g - wide.full_native).unstack()
shift = (seed_gain.other_record - seed_gain.sibling) * 100
summary = {
    "date": "2026-12-02",
    "evidence_commit": "46acba388cb834452fd801c7e8df861df207eb63",
    "source_sha256": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in source_paths.values()},
    "release_platform_counts": ratios.platform.value_counts().to_dict(),
    "paired_macro_f1_percent": (means.reindex(conditions)[methods] * 100).to_dict(orient="index"),
    "unit_gain_pp": gain.to_dict(),
    "gain_change_pp": float(shift.mean()),
    "seeds_gain_increases": int(shift.gt(0).sum()),
    "seeds_negative_to_positive": int((seed_gain.sibling.lt(0) & seed_gain.other_record.gt(0)).sum()),
    "acc_only_unit_gain_pp": acc_gain.to_dict(),
    "cross_model_note": "119-feature archival results use sklearn 1.2.2; the additional 66-feature control uses 1.8.0. Feature-count-dependent tree sampling also differs. This is not identification of one contextual feature's causal effect.",
    "interval_note": "Published participant bootstrap intervals conditional on one recording allocation and fixed fitted models; not independent training repetitions.",
}
(HERE / "verified_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
for svg in FIGURES.glob("*.svg"):
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))
