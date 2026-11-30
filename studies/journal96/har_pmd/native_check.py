"""Inspect the independent gravity channel and silent motion axes in scored openings."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "data/HAR_PMD_openings"


def check(folder):
    inventory = pd.read_csv(folder / "recordings.csv").merge(
        pd.read_csv(HERE / "members.csv", usecols=["record", "activity", "environment"]),
        on="record", validate="one_to_one")
    assert len(inventory) == 1440
    strata = []
    inventory["eligible"] = inventory.status.eq("eligible")
    inventory["immediate"] = inventory.eligible & inventory.offset_s.abs().lt(1.e-6)
    for field in ["person", "device", "activity", "environment"]:
        counts = inventory.groupby(field).agg(recordings=("record", "size"), eligible=("eligible", "sum"),
                                              immediate=("immediate", "sum")).reset_index(names="group")
        strata.append(counts.assign(field=field, after_break=counts.eligible-counts.immediate,
                                    excluded=counts.recordings-counts.eligible))
    pd.concat(strata, ignore_index=True).to_csv(folder / "enrolment.csv", index=False)
    inv = inventory[inventory.eligible]
    audit = []
    for r in inv.itertuples():
        with np.load(RAW / (Path(r.record).stem + ".npz")) as archive:
            v = archive["values"]
        t = v[:, 0]
        # Restrict to the first eligible stretch even if clock values recur later.
        valid = np.isfinite(v[:, :7]).all(axis=1)
        i = np.flatnonzero(valid)
        cuts = (np.diff(i) != 1) | (np.diff(t[i]) <= 0) | (np.diff(t[i]) > .150000001)
        for segment in np.split(i, np.flatnonzero(cuts) + 1):
            if len(segment) < 2 or abs(t[segment[0]] - r.start_time_s) > 1.e-6:
                continue
            if t[segment[-1]] - t[segment[0]] + np.median(np.diff(t[segment])) < 96 - 1.e-6:
                continue
            w = v[segment[t[segment] < r.end_exclusive_s]]
            break
        else:
            raise ValueError(f"No recorded opening for {r.record}")
        gravity = np.linalg.norm(w[:, 7:10], axis=1)
        audit.append(dict(record=r.record, person=r.person, device=r.device, samples=len(w),
                          median_gravity=float(np.nanmedian(gravity)),
                          zero_acc_samples=int((w[:,1:4] == 0).all(axis=1).sum()),
                          zero_gyro_samples=int((w[:,4:7] == 0).all(axis=1).sum())))
    out = pd.DataFrame(audit)
    out.to_csv(folder / "native_check.csv", index=False)
    print(out.median_gravity.describe().to_string())
    print("Silent accelerometer / gyroscope", (out.zero_acc_samples == out.samples).sum(),
          (out.zero_gyro_samples == out.samples).sum())


if __name__ == "__main__":
    check(Path(sys.argv[1]))
