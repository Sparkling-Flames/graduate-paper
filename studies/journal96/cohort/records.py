"""RIDI's native Android streams, preserving original rows, clocks and file boundaries."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/RIDI_v2_raw"


def records():
    with (HERE / "archive_records.csv").open(encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    for row in manifest:
        name = row["record"]
        streams = []
        for channel in ("linacce", "gyro"):
            path = DATA / name / f"{channel}.txt"
            if path.stat().st_size != int(row[f"{channel}_bytes"]):
                raise IOError(f"Missing or incomplete RIDI stream: {path}")
            arr = np.loadtxt(path, dtype=np.float64, comments="#")
            if arr.ndim != 2 or arr.shape[1] != 4:
                raise ValueError(f"Unexpected schema: {path}")
            streams.append(arr)
        a, g = streams
        # Android elapsed-realtime ns are integral with <2^53 in this release.
        # Share one zero point to preserve any offset between the two sensors.
        origin = min(a[0, 0], g[0, 0])
        if max(a[:, 0].max(), g[:, 0].max()) >= 2**53:
            raise ValueError(f"Timestamp beyond exact float64 integer range: {name}")
        yield {"record": name, "person": name.split("_", 1)[0], "device": None,
               "t_acc": (a[:, 0]-origin)*1e-9, "t_gyro": (g[:, 0]-origin)*1e-9,
               "acc": a[:, 1:], "gyro": g[:, 1:], "native_to_si": 1.0}


if __name__ == "__main__":
    rows = []
    for record in records():
        ta, tg = record["t_acc"], record["t_gyro"]
        rows.append((record["record"],record["person"],len(ta),len(tg),ta[0],tg[0],ta[-1],tg[-1],
                     np.median(np.diff(ta)),np.median(np.diff(tg)),
                     int((np.diff(ta)<=0).sum()),int((np.diff(tg)<=0).sum()),
                     int((np.diff(ta)>.15).sum()),int((np.diff(tg)>.15).sum())))
    with (HERE / "raw_clock_inventory.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["record","participant_prefix","acc_rows","gyro_rows","acc_start_s","gyro_start_s",
                    "acc_end_s","gyro_end_s","median_dt_acc_s","median_dt_gyro_s","acc_nonincrease",
                    "gyro_nonincrease","acc_gaps_over_150ms","gyro_gaps_over_150ms"])
        w.writerows(rows)
    print("RIDI recordings",len(rows),"prefixes",len({r[1] for r in rows}),
          "acc/gyro samples",sum(r[2] for r in rows),sum(r[3] for r in rows))
