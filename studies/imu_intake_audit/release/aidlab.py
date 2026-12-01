"""Compare matched physical recordings in public AIDLAB EDF v2/v3."""
from pathlib import Path
from zipfile import ZipFile
import argparse

import numpy as np
import pandas as pd


def decode_acceleration(payload):
    count = int(payload[252:256])
    offset = 256
    fields = {}
    for key, width in [("name",16), ("transducer",80), ("unit",8), ("min",8), ("max",8),
                       ("dmin",8), ("dmax",8), ("filter",80), ("samples",8), ("reserved",32)]:
        fields[key] = [payload[offset+i*width:offset+(i+1)*width].decode("ascii").strip()
                       for i in range(count)]
        offset += width*count
    assert offset == int(payload[184:192])
    lengths = np.array(fields["samples"], dtype=int)
    raw = np.frombuffer(payload, dtype="<i2", offset=offset).reshape(int(payload[236:244]), lengths.sum())
    columns = []
    units = []
    mins, maxs = [], []
    for axis in "xyz":
        channel = fields["name"].index("acceleration_"+axis)
        start = lengths[:channel].sum()
        digital = raw[:,start:start+lengths[channel]].flatten().astype(float)
        low, high, dlow, dhigh = [float(fields[k][channel]) for k in ["min","max","dmin","dmax"]]
        columns.append(low + (digital-dlow)*(high-low)/(dhigh-dlow))
        units.append(fields["unit"][channel])
        mins.append(low)
        maxs.append(high)
    assert len(set(units)) == len(set(mins)) == len(set(maxs)) == 1
    return np.stack(columns, axis=1), units[0], mins[0], maxs[0]


def paired_records(folder):
    results = []
    with ZipFile(folder/"v2.zip") as old, ZipFile(folder/"v3.zip") as new:
        def index(archive):
            paths = [p for p in archive.namelist() if p.lower().endswith(".edf")]
            names = {Path(p).name:p for p in paths}
            assert len(names) == len(paths)
            return names
        orig, revision = index(old), index(new)
        assert orig.keys() == revision.keys()
        for file in sorted(orig):
            a, u, vmin, vmax = decode_acceleration(old.read(orig[file]))
            b, w, wmin, wmax = decode_acceleration(new.read(revision[file]))
            assert a.shape == b.shape
            median = np.median(np.linalg.norm(a,axis=1))
            results.append({"record":file, "samples":len(a), "v2_dimension":u, "v3_dimension":w,
                            "v2_min":vmin, "v2_max":vmax, "v3_min":wmin, "v3_max":wmax,
                            "max_abs_difference":np.max(abs(a-b)), "median_v2_norm":median})
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path, help="Directory containing v2.zip and v3.zip")
    data = paired_records(parser.parse_args().archive_dir)
    data.to_csv(Path(__file__).with_name("aidlab_pairs.csv"), index=False)
    print(data.groupby(["v2_dimension","v3_dimension"]).samples.agg(["size","sum"]))
    print(data[["max_abs_difference","median_v2_norm"]].agg(["min","median","max"]))
