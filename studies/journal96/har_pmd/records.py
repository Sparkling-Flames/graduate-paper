"""HAR-PMD smartphone adapter. Column order and clock are exactly as published."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data/HAR_PMD_openings"


def inventory():
    with (HERE/"members.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model, _, os_version = (DATA/f"{row['person']}.txt").read_text(encoding="utf-8").partition("\n")
            if not model:
                raise ValueError(f"No device metadata for {row['record']}")
            yield {**row, "device": model, "os_version": os_version}


def records():
    for row in inventory():
        with np.load(DATA / (row["record"]+".npz"), allow_pickle=False) as saved:
            arr = saved["values"]
        if arr.ndim != 2 or arr.shape[1] != 10:
            raise ValueError(row["member"])
        yield {**row, "t": arr[:, 0], "acc": arr[:, 1:4], "gyro": arr[:, 4:7],
               "native_to_si": 1.0}


if __name__ == "__main__":
    output = []
    for row in inventory():
        with np.load(DATA / (row["record"]+".npz"), allow_pickle=False) as saved:
            arr = saved["values"]
            dt = np.diff(arr[:, 0])
            output.append(dict(**row, prefix_rows=len(arr), first_s=arr[0,0], last_s=arr[-1,0],
                               median_dt_s=np.nanmedian(dt), nonincreasing=int((dt<=0).sum()),
                               gaps_over150ms=int((dt>.150000001).sum()),
                               missing_rows=int((~np.isfinite(arr[:,:7]).all(axis=1)).sum()),
                               median_gravity_m_s2=np.nanmedian(np.linalg.norm(arr[:,7:10],axis=1)),
                               source_range_start=int(saved["source_start"]), bytes_read=int(saved["source_bytes"]),
                               complete_csv=bool(saved["whole"])))
    with (HERE/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    print(f"{len(output)} phone records, {len(set(r['person'] for r in output))} participants")
