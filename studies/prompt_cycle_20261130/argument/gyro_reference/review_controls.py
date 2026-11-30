"""Post-hoc controls on the archived 32-window batches. No target-label fitting."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from selector import G, fit_reference

CYCLE = Path(__file__).resolve().parents[2]
DATA = CYCLE.parents[1] / "data"
METHODS = ("paired_ratio", "separate_medians", "acc_q75", "acc_q90")


def statistics(x):
    acc, gyro = fit_reference(x)
    return np.array([np.median(acc - gyro), np.median(acc) - np.median(gyro),
                     np.quantile(acc, .75), np.quantile(acc, .90)])


def batches():
    sources = {"HHAR": "design/hhar_external", "HHAR_reordered": "design/hhar_external/local_order",
               "PAMAP2": "reading/pamap_unit"}
    for name, directory in sources.items():
        folder = CYCLE / directory
        with np.load(folder / "windows.npz") as f:
            x = f["x"]
        rows = pd.read_csv(folder / "windows.csv.gz")
        for batch in (("random32",) if name == "PAMAP2" else ("random32", "first32")):
            for _, group in rows[rows[batch]].groupby(["user", "device"]):
                yield name + "_" + batch, x[group.row.to_numpy()], 1.
    roster = pd.read_csv(CYCLE / "experiment/unit_choice/iphone_windows.csv")
    cols = [f"{field}.{a}" for field in ("userAcceleration", "rotationRate") for a in "xyz"]
    with ZipFile(DATA / "MotionSense_A_DeviceMotion.zip") as z:
        for _, g in roster.groupby("person"):
            windows = []
            for filename, selected in g.groupby("file"):
                with z.open(filename) as stream:
                    v = pd.read_csv(stream, usecols=cols)[cols].to_numpy()
                v = resample_poly(v, 2, 5, axis=0)
                w = v[:len(v)//60*60].reshape(-1, 60, 6).transpose(0, 2, 1)
                windows.extend(w[selected.window.to_numpy()])
            yield "iPhone_random32", np.stack(windows), G


def main():
    cols = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    with ZipFile(DATA / "DAGHAR_standardized_v2.zip") as z, z.open("standardized_view/UCI/train.csv") as f:
        x = pd.read_csv(f, usecols=cols)[cols].to_numpy().reshape(-1, 6, 60)
    ref = statistics(x)
    rows = []
    for domain, windows, native_to_si in batches():
        assert len(windows) == 32
        # Each statistic increases by log(G) if only the acceleration is multiplied by G.
        si = statistics(windows) + np.log(native_to_si)
        g_units = si - np.log(G)
        keeps_si = np.abs(si-ref) <= np.abs(si+np.log(G)-ref)
        converts_g = np.abs(g_units-ref) > np.abs(si-ref)
        rows.append(dict(domain=domain, n=1, **dict(zip(METHODS, (keeps_si & converts_g).astype(int)))))
    print(pd.DataFrame(rows).groupby("domain").sum().to_string())


if __name__ == "__main__":
    main()
