"""Run unchanged HHAR unit selectors on records from the PAMAP2 physical activity study."""
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
sys.path.insert(0, str(CYCLE / "design/hhar_external"))
import extract as hhar
import score
from selector import _log_rms, fit_ratio, choose_ratio

BLOCK_STARTS = {"hand": 3, "chest": 20, "ankle": 37}


def six_columns(base):
    return [base + offset for offset in [1, 2, 3, 7, 8, 9]]


def make_windows(archive):
    coverage, roster, windows = [], [], []
    columns = sorted({0, *[c for b in BLOCK_STARTS.values() for c in six_columns(b)]})
    for user in range(101, 110):
        pool = {site: [] for site in BLOCK_STARTS}
        for directory in ("Protocol", "Optional"):
            member = f"PAMAP2_Dataset/{directory}/subject{user}.dat"
            if member not in archive.namelist():
                continue
            with archive.open(member) as stream:
                raw = pd.read_csv(stream,sep=r"\s+",header=None,usecols=columns)
            for site, base in BLOCK_STARTS.items():
                values = raw[[0, *six_columns(base)]].dropna().to_numpy()
                t = np.rint(values[:, 0]*1e9).astype("int64")
                cuts = np.flatnonzero((np.diff(t) <= 0) | (np.diff(t) > hhar.MAX_GAP)) + 1
                starts, stops = np.r_[0, cuts], np.r_[cuts, len(t)]
                eligible = 0
                for i, j in zip(starts, stops):
                    if t[j-1] - t[i] < 449 * hhar.DT:
                        continue
                    a = np.empty(j-i, dtype=hhar.DTYPE)
                    g = np.empty_like(a)
                    a["t"] = g["t"] = t[i:j]
                    a["v"], g["v"] = values[i:j,1:4], values[i:j,4:7]
                    result = hhar.resample_segment(a,g,t[i],t[j-1])
                    if result is None:
                        continue
                    x, gravity, times = result
                    assert np.isfinite(x).all() and np.isfinite(gravity).all()
                    pool[site].append((directory,x,gravity,times))
                    eligible += len(times)
                coverage.append((user,site,directory,len(raw),len(t),len(starts),eligible))
        for site, segments in pool.items():
            if not segments:
                continue
            x = np.concatenate([s[1] for s in segments])
            gravity = np.concatenate([s[2] for s in segments])
            times = np.concatenate([s[3] for s in segments])
            dirs = np.concatenate([np.repeat(s[0],len(s[3])) for s in segments])
            if len(x)<32:
                continue
            pick = np.sort(np.random.default_rng(271).choice(len(x),32,replace=False))
            for idx in pick:
                roster.append((len(windows),user,site,int(idx),dirs[idx],times[idx],gravity[idx],True,False))
                windows.append(x[idx])
        print(f"Completed participant {user}", flush=True)
    pd.DataFrame(coverage,columns=["user","device","directory","rows","six_axis_rows","segments","eligible_windows"]
                 ).to_csv(HERE/"coverage.csv",index=False)
    pd.DataFrame(roster,columns=["row","user","device","candidate_id","directory","start_ns","raw_gravity_median","random32","first32"]
                 ).to_csv(HERE/"windows.csv.gz",index=False)
    np.savez_compressed(HERE/"windows.npz",x=np.stack(windows))


def add_ratio():
    decisions = pd.read_csv(HERE/"decisions.csv")
    decisions = decisions[decisions.method != 'ratio']
    ref = fit_ratio(score.official('UCI', 'train')[1].numpy())
    windows = np.load(HERE/'windows.npz')['x']
    meta = pd.read_csv(HERE/'windows.csv.gz')
    extra = []
    for example in decisions[decisions.method.eq('gyro_64')].itertuples():
        ids = meta.loc[(meta.user==example.user)&(meta.device==example.device),'row']
        assert len(ids)==32
        arr = windows[ids.to_numpy()].copy()
        if example.condition=='artificial_g':
            arr[:,:3] *= 1/score.G
        a, g = _log_rms(arr)
        delta = np.median(a-g)-ref
        chosen = choose_ratio(ref,arr)
        extra.append((example.user,example.device,example.batch,example.condition,'ratio',
                      example.raw_quiet_norm,abs(delta),abs(delta+np.log(score.G)),
                      chosen,chosen==(1 if example.condition=='native_SI' else score.G)))
    decisions = pd.concat([decisions,pd.DataFrame(extra,columns=decisions.columns)],ignore_index=True)
    decisions.to_csv(HERE/'decisions.csv',index=False)
    paired = decisions.pivot(index=["user","device","method"],columns="condition",values="correct").reset_index()
    paired["both"] = paired.native_SI & paired.artificial_g
    assert paired.groupby(['user','device']).size().eq(6).all()
    by_site = paired.groupby(["device","method"]).agg(
        groups=("user","size"),native_SI=("native_SI","sum"),artificial_g=("artificial_g","sum"),both=("both","sum"))
    by_site.to_csv(HERE/"by_site.csv")
    by_site.groupby('method').sum().to_csv(HERE/'scores.csv')
    paired.groupby(['user','method']).agg(groups=('device','size'),native_SI=('native_SI','sum'),
                       artificial_g=('artificial_g','sum'),both=('both','sum')).to_csv(HERE/'by_user.csv')
    print(by_site)


def main():
    with ZipFile(CYCLE.parents[1]/"data/PAMAP2_Dataset.zip") as archive:
        make_windows(archive)
    score.HERE = HERE
    with score.torch.inference_mode():
        score.main()
    add_ratio()


if __name__ == "__main__":
    main()
