"""Reproducible raw-prefix mechanism diagnostic; see protocol.md."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import io
import json
import struct
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "studies/journal96/har_pmd"
CACHE = ROOT / "data/journal_expansion_raw"
sys.path.insert(0, str(ROOT / "studies/journal96"))
import evaluate
from review_controls import statistics, METHODS, G
from selector import fit_reference

URL = "https://zenodo.org/api/records/7939223/files/data_publish.zip/content"
SIZE = 7288182191
COLS = ["Time"] + [f"{s}{a}" for s in ("LAcc", "Gyr", "Gra", "Acc") for a in "XYZ"]


def fetch(row):
    dest = CACHE / (row.record + ".npz")
    meta = CACHE / (row.record + ".json")
    if dest.exists() and meta.exists():
        return json.loads(meta.read_text())
    start, end = int(row.source_range_start), int(row.source_range_start + row.bytes_read - 1)
    for attempt in range(4):
        try:
            with urlopen(Request(f"{URL}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"}), timeout=60) as r:
                assert r.status == 206
                assert r.headers["Content-Range"] == f"bytes {start}-{end}/{SIZE}"
                b = r.read()
            assert len(b) == end - start + 1
            offset = int(row.header_offset) - start
            assert b[offset:offset+4] == b"PK\x03\x04", (row.record, offset)
            method = struct.unpack_from("<H", b, offset + 8)[0]
            n, extra = struct.unpack_from("<HH", b, offset + 26)
            assert b[offset+30:offset+30+n].decode() == row.member
            payload = b[offset+30+n+extra:offset+30+n+extra+int(row.compress_size)]
            assert method == 8
            raw = zlib.decompressobj(-15).decompress(payload)
            # A partial final line cannot be treated as a complete sensor sample.
            raw = raw[:raw.rfind(b"\n")+1]
            df = pd.read_csv(io.BytesIO(raw), usecols=COLS)[COLS]
            np.savez_compressed(dest, values=df.to_numpy(dtype=float))
            out = dict(record=row.record, url=URL, start=start, end=end,
                       sha256_range=hashlib.sha256(b).hexdigest(), rows=len(df), member=row.member)
            meta.write_text(json.dumps(out))
            return out
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def source_reference():
    cols = [f"{s}-{a}-{i}" for s in ("accel", "gyro") for a in "xyz" for i in range(60)]
    f = ROOT / "data/journal_expansion_source/UCI/train.csv"
    x = pd.read_csv(f, usecols=cols)[cols].to_numpy().reshape(-1, 6, 60)
    assert len(x) == 2420
    xd = x.copy()
    xd[:, :3] -= xd[:, :3].mean(axis=2, keepdims=True)
    return statistics(x)[:3], statistics(xd)[:3], np.quantile(fit_reference(x)[1], .25)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(OLD / "manifest.csv")
    first = manifest.sort_values(["person", "record"]).groupby("device", sort=True).person.first()
    cohort = manifest[manifest.person.isin(first.values) & manifest.environment.eq("indoor")]
    cohort = cohort.merge(pd.read_csv(OLD / "results/recordings.csv")[["record", "status"]], on="record", validate="one_to_one")
    cohort.to_csv(HERE / "cohort.csv", index=False)
    eligible = cohort[cohort.status.eq("eligible")].copy()
    assert len(cohort) == 240 and len(eligible) == 216
    downloaded = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        todo = {ex.submit(fetch, r): r.record for r in eligible.itertuples(index=False)}
        for fut in as_completed(todo):
            downloaded.append(fut.result())
            if len(downloaded) % 24 == 0:
                print(f"downloaded {len(downloaded)}/{len(eligible)}", flush=True)
    pd.DataFrame(downloaded).sort_values("record").to_csv(HERE / "download_manifest.csv", index=False)
    ref, ref_demean, cutoff = source_reference()
    old = pd.read_csv(OLD / "results/decisions.csv").query("policy == 'forced' and encoding == 'SI'").set_index(["record", "method"])
    scores, checks, physical = [], [], []
    sos = butter(3, .3, btype="highpass", fs=100, output="sos")
    for r in eligible.itertuples(index=False):
        v = np.load(CACHE / (r.record + ".npz"))["values"]
        t, la, gy, gr, ac = v[:, 0], v[:, 1:4], v[:, 4:7], v[:, 7:10], v[:, 10:13]
        x, info, status = evaluate.opening(dict(t=t, acc=la, gyro=gy))
        assert status == "eligible"
        start = info["start_time_s"]
        valid = (t >= start) & (t < start + 96)
        grid = np.arange(9600) / 100
        raw_acc = np.stack([np.interp(grid, t[valid]-start, ac[valid, j]) for j in range(3)])
        sub_acc = np.stack([np.interp(grid, t[valid]-start, (ac-gr)[valid, j]) for j in range(3)])
        views = {"native_lacc": x}
        for name, a in (("acc_minus_gra", sub_acc), ("hp03_raw_acc", sosfiltfilt(sos, raw_acc, axis=1))):
            y = x.copy()
            y[:, :3] = resample_poly(a, 1, 5, axis=1, padtype="line").reshape(3, 32, 60).transpose(1, 0, 2)
            views[name] = y
        xd = x.copy()
        xd[:, :3] -= xd[:, :3].mean(axis=2, keepdims=True)
        views["window_demean"] = xd
        for j, method in enumerate(METHODS[:3]):
            diff = float(statistics(x)[j] - old.loc[(r.record, method), "stat"])
            checks.append(dict(record=r.record, method=method, delta=diff))
            assert abs(diff) < 1e-10, (r.record, method, diff)
        norm = lambda a: float(np.sqrt(np.mean(a*a)))
        physical.append(dict(record=r.record, person=r.person, device=r.device, activity=r.activity,
                             native_rms=norm(la[valid]), subtract_rms=norm((ac-gr)[valid]),
                             native_minus_subtract_rms=norm((la-ac+gr)[valid]),
                             gyro_rms=norm(gy[valid]),
                             native_mean_norm=float(np.linalg.norm(la[valid].mean(axis=0))),
                             gyro_mean_norm=float(np.linalg.norm(gy[valid].mean(axis=0)))))
        for view, y in views.items():
            reference = ref_demean if view == "window_demean" else ref
            for duration in (12, 24, 48, 96):
                w = y[:duration//3]
                gyro = float(np.median(fit_reference(w)[1]))
                for encoding, multiplier, correct in (("SI", 1, "keep"), ("g", 1/G, "convert")):
                    z = w.copy()
                    z[:, :3] *= multiplier
                    for row in evaluate.decisions(z, reference, encoding, correct):
                        scores.append(dict(record=r.record, person=r.person, device=r.device, activity=r.activity,
                                           view=view, duration_s=duration, low_motion=gyro <= cutoff,
                                           gyro_log_rms=gyro, **row))
    df = pd.DataFrame(scores)
    df.to_csv(HERE / "decisions.csv.gz", index=False)
    pd.DataFrame(checks).to_csv(HERE / "reproduction_checks.csv", index=False)
    pd.DataFrame(physical).to_csv(HERE / "physical_diagnostics.csv", index=False)
    keys = ["view", "duration_s", "method", "policy"]
    summary = df.groupby(keys).agg(total=("record", "size"), auto=("auto", "sum"), wrong=("wrong", "sum")).reset_index()
    summary.to_csv(HERE / "fixed_summary.csv", index=False)
    ticket_keys = sorted(set(zip(df.record, df.encoding)))
    values = np.random.default_rng(917).permutation(len(ticket_keys))
    tickets = dict(zip(ticket_keys, values))
    q = df[df.policy.eq("forced")].copy()
    q["tie"] = [tickets[k] for k in zip(q.record, q.encoding)]
    queue = []
    for key, group in q.groupby(keys[:-1]):
        ranked = group.sort_values(["agree_subgroups", "distance", "tie"], ascending=[False, True, True]).copy()
        k = round(len(group)*13/17)
        ranked["rank"] = np.arange(1, len(ranked)+1)
        ranked["queue_auto"] = ranked["rank"] <= k
        queue.append(ranked)
    q = pd.concat(queue, ignore_index=True)
    q.to_csv(HERE / "ranked_queue.csv.gz", index=False)
    qs = q[q.queue_auto].groupby(keys[:-1]).agg(auto=("record", "size"), wrong=("wrong", "sum"),
                       low_motion_wrong=("wrong", lambda s: int(s[q.loc[s.index, "low_motion"]].sum()))).reset_index()
    qs["total"] = len(eligible)*2
    qs["review"] = qs.total - qs.auto
    qs.to_csv(HERE / "queue_summary.csv", index=False)
    print(qs[qs.method.eq("paired_ratio")].to_string(index=False), flush=True)
    (HERE / "source_reference.json").write_text(json.dumps(dict(reference=ref.tolist(), reference_demean=ref_demean.tolist(), gyro_cutoff=float(cutoff)), indent=2) + "\n")


if __name__ == "__main__":
    main()
