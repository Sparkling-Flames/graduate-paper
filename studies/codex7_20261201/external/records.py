"""SHL preview movement records, maintaining all initial missing rows and source clocks."""
from pathlib import Path
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"data/SHL_preview_openings"


def records():
    with (HERE/"members.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==36
    for row in rows:
        with np.load(DATA/(row["record"]+".npz"), allow_pickle=False) as saved:
            a=saved["values"]
        yield dict(**row, device="Huawei Mate 9", t=(a[:,0]-a[0,0])*0.001,
                   acc=a[:,1:4],gyro=a[:,4:7],native_to_si=1.)
