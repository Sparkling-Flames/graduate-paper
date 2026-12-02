"""Count exact posture-summary matches between training and test using the frozen pairing."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from run import HERE, attitude_summary, swap_sets


def main(data):
    selected = pd.read_csv(HERE / "source_alignment.csv")
    with ZipFile(data / "DAGHAR_standardized_v2.zip") as z:
        tables = [pd.read_csv(z.open(f"standardized_view/MotionSense/{s}.csv"), usecols=["csv", "user", "activity code"])
                  for s in ("train", "validation", "test")]
    records = pd.concat(tables).drop_duplicates().sort_values("csv").reset_index(drop=True)
    assert records.csv.is_unique
    meta, prefix, local = [], [], []
    with ZipFile(data / "MotionSense_A_DeviceMotion.zip") as z:
        for rid, rows in selected.groupby("record", sort=True):
            record = records.loc[rid]
            angles = pd.read_csv(z.open("A_DeviceMotion_data/" + record["csv"]),
                                 usecols=["attitude.roll", "attitude.pitch", "attitude.yaw"]).to_numpy()
            for slot, w in enumerate(sorted(rows.window)):
                prefix.append(attitude_summary(angles[:150]))
                local.append(attitude_summary(angles[150*w:150*(w+1)]))
                meta.append((rid, record.user, record["activity code"], slot, record.user % 2, w))
    meta = pd.DataFrame(meta, columns=["record","person","label","win","platform","release_window"])
    test, plans = swap_sets(meta)
    archived = np.load(HERE / "predictions.npz")
    for col, key in (("person", "person"), ("record", "record"), ("release_window", "window"), ("label", "truth")):
        np.testing.assert_array_equal(meta[col].to_numpy()[test], archived[key])
    counts = []
    for kind, features in (("recording_prefix", prefix), ("window_local", local)):
        unique, group = np.unique(np.stack(features), return_inverse=True, axis=0)
        matches = np.zeros((2,len(test)), dtype=bool)
        for train, seen in plans:
            hit = np.isin(group[test], group[train])
            matches[0,seen] = hit[seen]
            matches[1,~seen] = hit[~seen]
        for same, seen in zip((True,False), matches):
            counts.append((kind, same, len(unique), int(seen.sum()), len(test)))
    result = pd.DataFrame(counts, columns=["attachment","same_training_record","distinct_contexts",
                                           "test_windows_with_exact_context_in_train","test_windows"])
    result.to_csv(HERE / "attachment_matches.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
