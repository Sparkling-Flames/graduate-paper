"""Post-hoc policy: refer all batches below the original source gyro quartile."""
from pathlib import Path
import sys

import pandas as pd

from queue_analysis import as_count, count_table, POINTS


def run(folder):
    data = pd.read_csv(folder / "ranked_submissions.csv.gz")
    # If there are too few above-threshold inputs, the unused automatic capacity is reported.
    curves = []
    for method, rows in data.groupby("method"):
        rows = rows.sort_values("rank").copy()
        allowed = ~rows.low_motion
        eligible_rank = allowed.cumsum()
        for name, frac in POINTS.items():
            k = as_count(frac, len(rows))
            selected = allowed & eligible_rank.le(k)
            counts = count_table(rows.assign(selected=selected), ["method"])
            curves.append(counts.assign(point=name, requested=k))
    output = pd.concat(curves, ignore_index=True)
    output.to_csv(folder / "posthoc_defer_low.csv", index=False)
    print(output.query("point=='primary_13_of_17'")[["method","requested","auto","si_auto","g_auto","si_wrong","g_wrong"]].to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
