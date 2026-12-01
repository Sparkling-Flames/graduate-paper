"""Freeze a class-enriched sample on original labels before comparing classifier outputs."""
import ast
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "imu_intake_audit" / "extrasensory"))
from samples import platform_map


def combinations(cache):
    notebook = cache / "02-label_mapping_multiclass_extrasensory.ipynb"
    source = json.loads(notebook.read_text(encoding="utf8"))["cells"][0]["source"]
    mapping, = [assignment.value for assignment in ast.parse("".join(source)).body
                if isinstance(assignment, ast.Assign)]
    return ast.literal_eval(mapping)


def members(archive):
    return {item.split("/")[-1].split(".")[0]: item for item in archive.namelist()
            if item.endswith("csv.gz")}


def choose(cache):
    mapping = combinations(cache)
    platforms = platform_map(cache)
    rng = np.random.default_rng(917)
    rows = []
    with (ZipFile(cache / "original_labels.zip") as labels_zip,
          ZipFile(cache / "locations.zip") as gps_zip, ZipFile(cache / "features.zip") as features_zip):
        labs, locs, files = map(members, (labels_zip, gps_zip, features_zip))
        for person, uid in enumerate(sorted(files), 1):
            if uid not in locs:
                continue
            labels = pd.read_csv(labels_zip.open(labs[uid]), compression="gzip")
            labels.columns = labels.columns.str.removeprefix("original_label:")
            labels["classe"] = None
            for acts, label in mapping.items():
                labels.loc[labels[list(acts)].eq(1).all(axis=1), "classe"] = label
            loc = pd.read_csv(gps_zip.open(locs[uid]), compression="gzip").dropna(subset=["latitude"])
            signals = pd.read_csv(features_zip.open(files[uid]), compression="gzip",
                                  usecols=["timestamp","raw_acc:magnitude_stats:mean","audio_naive:mfcc0:mean"]).dropna()
            eligible = (labels[["timestamp","classe"]].dropna()
                        .merge(loc[["timestamp"]], validate="1:1")
                        .merge(signals[["timestamp"]], validate="1:1"))
            for label, group in eligible.groupby("classe", sort=True):
                ts = np.sort(group.timestamp.to_numpy())
                for t in sorted(rng.choice(ts, size=min(3, len(ts)), replace=False)):
                    rows.append(dict(uid=uid, timestamp=t, person=person, platform=platforms[uid], classe=label))
    out = pd.DataFrame(rows)
    assert not out.duplicated(["uid", "timestamp"]).any()
    out.to_csv(cache / "attoumi_sample.csv", index=False)
    print(out.groupby("platform").agg(records=("person","size"), people=("person","nunique"), classes=("classe","nunique")))


if __name__ == "__main__":
    choose(Path(sys.argv[1]))
