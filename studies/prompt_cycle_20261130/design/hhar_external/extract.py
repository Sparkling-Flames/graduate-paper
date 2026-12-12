"""HHAR phone six-axis windows paired by same-device OS time, never using activity labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from collections import Counter
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, resample_poly

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "data"
T = "Creation_Time"
AX = ["x", "y", "z"]
DT = 20_000_000
MAX_GAP = 150_000_000
DTYPE = np.dtype([("t", "<i8"), ("v", "<f4", (3,))])
B, A = butter(3, 0.3 / 25, btype="high")


def spool(z, tmp, kind):
    counters = Counter()
    columns = [T, "User", "Device", *AX]
    with z.open(f"Activity recognition exp/Phones_{kind}.csv") as f:
        for frame in pd.read_csv(f, usecols=columns, dtype={T:"int64", **{k:"float32" for k in AX}}, chunksize=250000):
            for (u, dev), g in frame.groupby(["User", "Device"], sort=False):
                assert np.isfinite(g[AX].to_numpy()).all()
                rows = np.empty(len(g), dtype=DTYPE)
                rows["t"] = g[T]
                rows["v"] = g[AX]
                with (tmp / f"{kind}_{u}_{dev}.bin").open("ab") as out:
                    rows.tofile(out)
                counters[u, dev] += len(rows)
    return counters


def continuous(rows, local_order):
    t = rows["t"]
    dt = np.diff(t)
    if not local_order:
        return np.split(rows, np.flatnonzero((dt <= 0) | (dt > MAX_GAP)) + 1)
    out = []
    for block in np.split(rows, np.flatnonzero(np.abs(dt) > MAX_GAP) + 1):
        ordered = block[np.argsort(block["t"],kind="stable")]
        dup = np.flatnonzero(np.diff(ordered["t"])==0)
        conflicting = ordered["t"][dup[(ordered["v"][dup]!=ordered["v"][dup+1]).any(axis=1)]]
        ordered = ordered[np.r_[True, np.diff(ordered["t"])>0]]
        for piece in np.split(ordered, np.searchsorted(ordered["t"], np.unique(conflicting))):
            if len(piece) and piece["t"][0] in conflicting:
                piece = piece[1:]
            if len(piece):
                out.append(piece)
    return out


def resample_segment(a, g, start, end):
    t = np.arange(start, end + 1, DT)
    # Coordinates relative to their shared grid origin preserve nanosecond differences.
    def interp(arr):
        return np.column_stack([np.interp(t - start, arr["t"] - start, arr["v"][:, j]) for j in range(3)])
    raw_a = interp(a)
    raw_g = interp(g)
    hp = filtfilt(B, A, raw_a, axis=0)
    six = resample_poly(np.column_stack([hp, raw_g]), 2, 5, axis=0)
    # Exclude 3 s at both ends using physical duration before resampling.
    n = int(((end - start) // DT + 1 - 300) // 150)
    if n <= 0:
        return None
    six = six[60:60 + 60*n].reshape(n, 60, 6).transpose(0, 2, 1).astype("float32")
    raw_norm = np.linalg.norm(raw_a[150:150+150*n], axis=1).reshape(n, 150)
    return six, np.median(raw_norm, axis=1), start + 3_000_000_000 * np.arange(1, n+1, dtype=np.int64)


def main(local_order=False):
    output = HERE / "local_order" if local_order else HERE
    output.mkdir(exist_ok=True)
    summary, inventory, winmeta = [], [], []
    features = []
    with TemporaryDirectory() as temp, ZipFile(DATA / "HHAR_activity.zip") as z:
        tmp = Path(temp)
        sensors = {}
        for kind in ("accelerometer", "gyroscope"):
            sensors[kind] = spool(z, tmp, kind)
            print(kind, sum(sensors[kind].values()), "rows", flush=True)
        for u, dev in sorted(set.union(*[set(v) for v in sensors.values()])):
            counts = [s[(u,dev)] for s in sensors.values()]
            inventory.append((u,dev,*counts))
            if not all(counts):
                continue
            a, g = [continuous(np.fromfile(tmp / f"{k}_{u}_{dev}.bin", dtype=DTYPE), local_order) for k in sensors]
            ga = np.array([v["t"][0] for v in g])
            gb = np.array([v["t"][-1] for v in g])
            candidates = []
            stats = Counter()
            for ra in a:
                left, right = ra["t"][[0, -1]]
                for gi in np.flatnonzero((gb >= left) & (ga <= right)):
                    start, end = max(ga[gi],left), min(gb[gi],right)
                    stats["overlaps"] += 1
                    if (end - start) < 449*DT:
                        stats["short"] += 1
                        continue
                    segment = resample_segment(ra, g[gi], start, end)
                    if segment is not None:
                        candidates.append(segment)
            if not candidates:
                summary.append((u,dev,len(a),len(g),stats["overlaps"],stats["short"],0,0))
                continue
            x, gravity, starts = [np.concatenate(arr) for arr in zip(*candidates)]
            order = np.argsort(starts, kind="stable")
            x, gravity, starts = x[order], gravity[order], starts[order]
            if local_order:
                keep = []
                next_start = -1
                for i, t in enumerate(starts):
                    if t >= next_start:
                        keep.append(i)
                        next_start = t + 3_000_000_000
                x, gravity, starts = x[keep], gravity[keep], starts[keep]
            # A physical timestamp cannot enter two nominal windows in this pair.
            assert np.all(np.diff(starts) >= 3_000_000_000), (u,dev)
            n = len(starts)
            selected = 0
            if n >= 32:
                first = np.arange(32)
                random = np.random.default_rng(271).choice(n, 32, replace=False)
                for i in np.union1d(first,random):
                    features.append(x[i])
                    winmeta.append((len(features)-1,u,dev,int(i),int(starts[i]),float(gravity[i]),i in first,i in random))
                    selected += 1
            summary.append((u,dev,len(a),len(g),stats["overlaps"],stats["short"],n,selected))
    pd.DataFrame(inventory,columns=["user","device","accel_rows","gyro_rows"]).to_csv(output/"inventory.csv",index=False)
    pd.DataFrame(summary,columns=["user","device","accel_segments","gyro_segments","overlapping_segments","too_short","eligible_windows","saved"]).to_csv(output/"coverage.csv",index=False)
    pd.DataFrame(winmeta,columns=["row","user","device","candidate_id","start_ns","raw_gravity_median","first32","random32"]).to_csv(output/"windows.csv.gz",index=False)
    np.savez_compressed(output/"windows.npz", x=np.stack(features))
    print(len(features), "retained windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-order", action="store_true")
    main(parser.parse_args().local_order)
