"""Challenge a homogeneous-feature test with known omissions and duplicate conversions."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "classifier"))
from extract import feature_function, G, stem
from select_records import members

# Degrees in the published feature order, repeated for X/Y/Z.
DEGREES = np.repeat([1,1,1,1,1,1,1,1,0,0,2,1,2,0,0,3,4,1,1,1,1,0], 3)


def audit(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    android = sample[sample.platform == "android"].drop_duplicates("person")
    extract = feature_function(cache)
    feature = "raw_acc:magnitude_stats:mean"
    rows = []
    with ZipFile(cache / "features.zip") as z:
        files = members(z)
        for row in android.itertuples():
            raw = np.loadtxt(cache / "attoumi_raw" / (stem(row.person, row.timestamp) + "_acc.dat"))[:, 1:]
            df = pd.DataFrame(raw[:200], columns=["X", "Y", "Z"])
            official = pd.read_csv(z.open(files[row.uid]), compression="gzip", usecols=["timestamp", feature])
            ref = official.set_index("timestamp").at[row.timestamp, feature]
            for chain, factor in [("divide_once", 1/G), ("omit", 1.), ("divide_twice", 1/G**2)]:
                before = extract(df * factor, 0, 200).iloc[0].to_numpy()
                after = extract((df * G) * factor, 0, 200).iloc[0].to_numpy()
                agreement = np.isclose(after, before * G**DEGREES, rtol=1e-7, atol=1e-10)
                magnitude = np.linalg.norm(raw * factor, axis=1).mean()
                rows.append((chain, row.person, int(agreement.sum()), bool(agreement.all()),
                             np.isclose(magnitude, ref, rtol=1e-4, atol=1e-4), magnitude / ref))
    rows = pd.DataFrame(rows, columns=["chain","person","passing_features","all_pass","anchor_pass","ratio"])
    out = rows.groupby("chain").agg(files=("person","size"), homogeneous_features=("passing_features","sum"),
                                    homogeneous_files=("all_pass","sum"), match_official=("anchor_pass","sum"),
                                    median_to_official=("ratio","median"))
    out.to_csv(HERE / "scale_controls.csv", float_format="%.8f")
    print(out.to_string())


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
