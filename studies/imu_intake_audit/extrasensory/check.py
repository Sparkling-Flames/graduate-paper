"""Audit the UCSD ExtraSensory release. Export anonymous participant ordinals only."""
import argparse
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MAG = "raw_acc:magnitude_stats:mean"
ON_TABLE = "label:PHONE_ON_TABLE"


def band(value):
    if pd.isna(value):
        return "missing"
    if 0.75 <= value <= 1.25:
        return "near_one"
    if 7.35 <= value <= 12.26:
        return "near_9_8"
    return "outside"


def analyze(archive):
    records = []
    with zipfile.ZipFile(archive) as z:
        files = sorted(name for name in z.namelist() if name.endswith(".features_labels.csv.gz"))
        for ordinal, name in enumerate(files, 1):
            with z.open(name) as f:
                d = pd.read_csv(f, compression="gzip", usecols=[MAG, ON_TABLE])
            for subset, values in (("on_table", d.loc[d[ON_TABLE].eq(1), MAG]),
                                   ("all", d[MAG])):
                x = values[np.isfinite(values)]
                median = float(x.median()) if len(x) else np.nan
                n_one = int(x.between(.75, 1.25).sum())
                n_si = int(x.between(7.35, 12.26).sum())
                records.append(dict(person_order=ordinal, subset=subset, rows=len(values),
                                    valid=len(x), near_one=n_one, near_9_8=n_si,
                                    outside=len(x)-n_one-n_si, median=median,
                                    median_band=band(median)))
    df = pd.DataFrame(records)
    assert len(files) == 60 and len(df) == 120
    assert (df.near_one + df.near_9_8 + df.outside == df.valid).all()
    df.to_csv(HERE/"person_scales.csv", index=False)
    print(df.groupby(["subset","median_band"]).agg(
        people=("person_order", "size"), valid=("valid","sum"), one=("near_one","sum"),
        si=("near_9_8","sum"), outside=("outside","sum"), low=("median","min"),
        high=("median","max")).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    analyze(parser.parse_args().archive)
