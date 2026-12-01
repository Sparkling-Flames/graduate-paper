"""Replay the RMS columns of Attoumi et al. on the public ExtraSensory openings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
G = 9.80665
THRESHOLD = np.sqrt(G)


def replay(cache, feature_function=None):
    selections = pd.read_csv(cache / "selected.csv").query("selection == 'opening'")
    assert len(selections) == selections.person_order.nunique() == 60
    rows = []
    for rec in selections.itertuples():
        path = cache / f"{rec.person_order:02}_opening_raw_acc.dat"
        raw = pd.read_csv(path, sep=" ", header=None)
        raw.drop(0, axis=1, inplace=True)
        raw.columns = ["X", "Y", "Z"]
        factor = G if rec.platform == "android" else 1.
        for seconds in (5, 10, 20):
            size = 40 * seconds
            for start in range(0, len(raw) - size + 1, size):
                window = raw[start:start + size]
                native = (window ** 2).mean().pow(0.5)
                common = ((window/factor) ** 2).mean().pow(0.5)
                assert np.allclose(native / factor, common)
                if feature_function is not None:
                    for frame, result in ((raw, native), (raw/factor, common)):
                        out = feature_function(frame, start, start + size)
                        assert np.array_equal(result.to_numpy(), out[["rms_X", "rms_Y", "rms_Z"]].iloc[0].to_numpy())
                rows.append(dict(person_order=rec.person_order, platform=rec.platform,
                                 nominal_seconds=seconds, start_sample=start, raw_samples=len(raw),
                                 rms_native=np.linalg.norm(native), rms_common_g=np.linalg.norm(common)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE/"extrasensory_reuse_windows.csv",index=False)
    people = df.groupby(["nominal_seconds", "platform", "person_order"], as_index=False).agg(
        windows=("start_sample", "size"), rms_native=("rms_native","median"), rms_common_g=("rms_common_g","median"))
    people["predict_android_native"] = people.rms_native > THRESHOLD
    people["predict_android_common_g"] = people.rms_common_g > THRESHOLD
    counts = people.groupby(["nominal_seconds", "platform"]).agg(
        people=("person_order","size"), windows=("windows","sum"), native_predict_android=("predict_android_native","sum"),
        common_g_predict_android=("predict_android_common_g","sum"), native_group_median=("rms_native","median"),
        common_g_group_median=("rms_common_g","median"))
    counts.to_csv(HERE/"extrasensory_reuse_scores.csv")
    print(counts.to_string())
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    replay(parser.parse_args().cache)
