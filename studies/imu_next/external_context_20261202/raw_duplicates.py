"""Follow up identical opening summaries in distinct public MotionSense files."""
from pathlib import Path
import itertools
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from run import HERE, attitude_summary


def main(data):
    with ZipFile(data / "MotionSense_A_DeviceMotion.zip") as z:
        files = sorted(n for n in z.namelist() if re.fullmatch(r"A_DeviceMotion_data/[a-z]+_[0-9]+/sub_[0-9]+\.csv", n))
        summaries = []
        for f in files:
            angles = pd.read_csv(z.open(f), nrows=150, usecols=["attitude.roll", "attitude.pitch", "attitude.yaw"])
            assert len(angles) == 150 and np.isfinite(angles.to_numpy()).all()
            summaries.append(attitude_summary(angles.to_numpy()))
        unique, inverse, counts = np.unique(np.stack(summaries), axis=0, return_inverse=True, return_counts=True)
        pairs = []
        for key in np.flatnonzero(counts > 1):
            for a, b in itertools.combinations(np.flatnonzero(inverse == key), 2):
                names = [files[a], files[b]]
                frames = [pd.read_csv(z.open(n)) for n in names]
                pd.testing.assert_index_equal(frames[0].columns, frames[1].columns)
                arrays = [frame.iloc[:,1:].to_numpy() for frame in frames]
                n = min(map(len, arrays))
                equal = (arrays[0][:n] == arrays[1][:n]).all(axis=1)
                prefix = np.flatnonzero(~equal)
                pairs.append(dict(first=names[0].removeprefix("A_DeviceMotion_data/"),
                                  second=names[1].removeprefix("A_DeviceMotion_data/"),
                                  first_rows=len(arrays[0]), second_rows=len(arrays[1]),
                                  equal_leading_rows=int(prefix[0]) if len(prefix) else n,
                                  equal_rows_in_common_span=int(equal.sum()),
                                  channels=arrays[0].shape[1], same_bytes=z.read(names[0]) == z.read(names[1])))
    out = pd.DataFrame(pairs)
    out.to_csv(HERE / "matching_public_raw_files.csv", index=False)
    with ZipFile(data / "DAGHAR_standardized_v2.zip") as dag:
        parts = [pd.read_csv(dag.open(f"standardized_view/MotionSense/{split}.csv"), usecols=["csv","window"])
                 .assign(split=split) for split in ("train", "validation", "test")]
    rows = pd.concat(parts)
    releases = []
    for row in out.itertuples():
        groups = []
        for member in (row.first, row.second):
            group = rows[rows.csv.eq(member)]
            assert group.split.nunique() == 1
            groups.append(group)
        releases.append(dict(first=row.first, first_split=groups[0].split.iloc[0], first_windows=len(groups[0]),
                             second=row.second, second_split=groups[1].split.iloc[0], second_windows=len(groups[1]),
                             shared_window_numbers=len(set(groups[0].window) & set(groups[1].window))))
    pd.DataFrame(releases).to_csv(HERE / "matching_files_daghar.csv", index=False)
    print("public files", len(files), "distinct opening summaries", len(unique))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
