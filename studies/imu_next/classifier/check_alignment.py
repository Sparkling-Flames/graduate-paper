"""Validate joined raw files against the independently published 20-second feature rows."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

from extract import G, stem
from select_records import members


def verify(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    acc = "raw_acc:magnitude_stats:mean"
    mfcc = "audio_naive:mfcc0:mean"
    results = []
    with ZipFile(cache / "features.zip") as z:
        files = members(z)
        for uid, group in sample.groupby("uid"):
            official = pd.read_csv(z.open(files[uid]), compression="gzip", usecols=["timestamp", acc, mfcc]).set_index("timestamp")
            for r in group.itertuples(index=False):
                with np.load(cache / "attoumi_features" / (stem(r.person, r.timestamp)+".npz")) as f:
                    reference = official.loc[r.timestamp]
                    results.append((r.platform, "acc_mean_magnitude", f["mean_raw_magnitude"].item(), reference[acc]))
                    results.append((r.platform, "audio_mfcc0_mean", f["mfcc"][0], reference[mfcc]))
    all_rows = pd.DataFrame(results, columns=["platform","channel","raw","published"])
    rows = []
    for (platform,channel), g in all_rows.groupby(["platform","channel"]):
        diff = abs(g.raw - g.published)
        report = dict(platform=platform,channel=channel,n=len(g),pearson=g.raw.corr(g.published),
                         median_absolute_difference=diff.median(), max_absolute_difference=diff.max(),
                         close_1e_4=int(np.isclose(g.raw,g.published,rtol=1e-4,atol=1e-4).sum()))
        if channel == "acc_mean_magnitude":
            native_over_published = g.raw / g.published
            expected = G if platform == "android" else 1.0
            alternative = 1.0 if platform == "android" else G
            near_expected = abs(np.log(g.raw / expected)) < abs(np.log(g.raw / alternative))
            ratio_agrees = np.abs(np.log(native_over_published / expected)) < np.abs(np.log(native_over_published / alternative))
            report.update(raw_to_published_min=native_over_published.min(),
                          ratio_nearer_platform_factor=int(ratio_agrees.sum()),
                          ratio_within_1pct_of_factor=int(np.isclose(native_over_published,expected,rtol=.01,atol=0).sum()),
                          harmonized_close_1e_4=int(np.isclose(g.raw/expected,g.published,rtol=1e-4,atol=1e-4).sum()),
                          raw_to_published_median=native_over_published.median(),
                          raw_to_published_max=native_over_published.max(),
                          native_magnitude_median=g.raw.median(),
                          near_platform_one_g=int(near_expected.sum()))
        rows.append(report)
    report = pd.DataFrame(rows)
    report.to_csv(Path(__file__).with_name("alignment.csv"), index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
