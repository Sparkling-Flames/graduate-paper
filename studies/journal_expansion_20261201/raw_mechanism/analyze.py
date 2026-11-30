"""Post-outcome offset decomposition and paired processing comparisons.

This script explains the fixed-view diagnostic; it does not tune any rule.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "studies/journal96"))
from evaluate import opening


def main():
    cohort = pd.read_csv(HERE / "cohort.csv").query("status == 'eligible'")
    decisions = pd.read_csv(HERE / "decisions.csv.gz")
    rows = []
    for row in cohort.itertuples():
        v = np.load(ROOT / "data/journal_expansion_raw" / f"{row.record}.npz")["values"]
        x, _, status = opening(dict(t=v[:, 0], acc=v[:, 1:4], gyro=v[:, 4:7]))
        assert status == "eligible"
        a = x[:, :3]
        dc = a.mean(axis=2, keepdims=True)
        fraction = np.sum(dc**2, axis=(1, 2))*60 / np.sum(a**2, axis=(1, 2))
        rows.append(dict(record=row.record, activity=row.activity,
                         window_dc_energy_fraction_median=np.median(fraction)))
    base = decisions.query("view == 'native_lacc' and duration_s == 96 and method == 'paired_ratio' and policy == 'forced' and encoding == 'g'")
    offsets = pd.DataFrame(rows).merge(base[["record", "wrong", "gyro_log_rms", "stat"]], on="record", validate="one_to_one")
    offsets.to_csv(HERE / "posthoc_offset_diagnostic.csv", index=False)
    offsets.query("activity == 'still'").groupby("wrong").agg(
        n=("record", "size"), median_dc_energy_fraction=("window_dc_energy_fraction_median", "median"),
        median_gyro_rms=("gyro_log_rms", lambda s: np.exp(s.median()))
    ).to_csv(HERE / "posthoc_still_offset_summary.csv")
    f = decisions.query("duration_s == 96 and method == 'paired_ratio' and policy == 'forced'")
    pivot = f.pivot(index=["record", "encoding"], columns="view", values="wrong")
    comparisons = []
    for view in ["acc_minus_gra", "hp03_raw_acc", "window_demean"]:
        a, b = pivot.native_lacc, pivot[view]
        comparisons.append(dict(view=view, inputs=len(pivot), native_errors=int(a.sum()),
                                view_errors=int(b.sum()), corrected=int((a & ~b).sum()),
                                newly_wrong=int((~a & b).sum())))
    pd.DataFrame(comparisons).to_csv(HERE / "paired_processing_effects.csv", index=False)
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
