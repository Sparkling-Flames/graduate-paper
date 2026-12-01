"""Check the physical meaning of UCI and KuHar acceleration in the two DAGHAR views."""
from pathlib import Path
from zipfile import ZipFile
import argparse

import numpy as np
import pandas as pd


def check(data):
    metrics, starts = [], []
    with ZipFile(data/"HAPT_source.zip") as raw:
        for view, archive in [("baseline", "DAGHAR_baseline.zip"), ("standardized", "DAGHAR_standardized_v2.zip")]:
            with ZipFile(data/archive) as source:
                for ds in ["UCI", "KuHar"]:
                    for split in ["train", "validation", "test"]:
                        name, = [n for n in source.namelist() if n.endswith(f"{ds}/{split}.csv")]
                        with source.open(name) as f:
                            d = pd.read_csv(f, usecols=lambda c:c.startswith("accel-") or c in
                                            {"index","user","txt","standard activity code"})
                        cols = [c for c in d if c.startswith("accel-x-")]
                        def axis_cols(axis):
                            return [f"accel-{axis}-{i}" for i in range(len(cols))]
                        mean = np.stack([d[axis_cols(axis)].mean(axis=1) for axis in "xyz"],axis=1)
                        metrics.append(pd.DataFrame({"view":view,"dataset":ds,"split":split,"person":d.user,
                                        "activity":d["standard activity code"], "mean_vector_norm":np.linalg.norm(mean,axis=1)}))
                        if ds == "UCI" and view == "baseline":
                            for record, chunk in d.groupby("txt"):
                                path = "RawData/" + Path(record).name.replace("gyro_", "acc_")
                                with raw.open(path) as rr:
                                    a = np.loadtxt(rr)
                                observed = chunk[[f"accel-{k}-0" for k in "xyz"]].to_numpy()
                                expected = a[chunk["index"].to_numpy(dtype=int)]
                                diff = np.max(abs(expected-observed), axis=1)
                                starts.append({"file":path,"split":split,"windows":len(chunk),
                                               "starts_matched":(diff<=1e-6).sum(),"max_abs_diff":diff.max()})
    d = pd.concat(metrics,ignore_index=True)
    keys = ["view","dataset","split","activity"]
    summarized = d.groupby(keys).agg(windows=("mean_vector_norm","size"), median_norm=("mean_vector_norm","median"),
                                     min_norm=("mean_vector_norm","min"),max_norm=("mean_vector_norm","max"))
    summarized.to_csv(Path(__file__).with_name("daghar_activities.csv"))
    pd.DataFrame(starts).to_csv(Path(__file__).with_name("daghar_sources.csv"),index=False)
    static = d[d.activity.isin([0,1])].groupby(["view","dataset"]).mean_vector_norm.agg(["size","median","min","max"])
    static.to_csv(Path(__file__).with_name("daghar_sit_stand.csv"))
    print(static, pd.DataFrame(starts).agg({"windows":"sum","starts_matched":"sum","max_abs_diff":"max"}),sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    check(parser.parse_args().data)
