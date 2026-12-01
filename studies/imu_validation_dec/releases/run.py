"""Compare centering and peer evidence using the two already-published MotionSense signals."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "studies/prompt_cycle_20261130/argument/gyro_reference"))
from selector import G, fit_reference

COLS = [f"{s}-{a}-{i}" for s in ("accel", "gyro") for a in "xyz" for i in range(60)]
VIEWS = ("original", "centered")
BUDGETS = (115, 135, 143, 150)


def log_signals(windows, view):
    if view == "centered":
        windows = windows.copy()
        windows[:, :3] -= windows[:, :3].mean(axis=2, keepdims=True)
    return fit_reference(windows)


def source():
    with ZipFile(DATA / "DAGHAR_standardized_v2.zip") as z:
        frame = pd.read_csv(z.open("standardized_view/UCI/train.csv"), usecols=COLS)
    windows = frame[COLS].to_numpy().reshape(-1,6,60)
    assert len(windows) == 2420
    refs = {}
    for view in VIEWS:
        acc, gyro = log_signals(windows, view)
        refs[view] = np.median(acc-gyro)
    cutoff = np.quantile(gyro, .25)
    assert np.allclose([*refs.values(),cutoff], [1.3772540103365705,1.3733642313349705,-3.5510526809695064],
                       rtol=0,atol=1e-12)
    return refs, cutoff


def paired_windows():
    # Same published cells and alignment as release_audit/published.py, re-ordered in time.
    with ZipFile(DATA / "DAGHAR_standardized_v2.zip") as z:
        d = pd.read_csv(z.open("standardized_view/MotionSense/test.csv"))
    raw_cols = [f"{s}.{a}" for s in ("userAcceleration", "rotationRate") for a in "xyz"]
    assert not d.duplicated(["csv","window"]).any()
    with ZipFile(DATA / "MotionSense_A_DeviceMotion.zip") as z:
        for name, group in d.groupby("csv"):
            g = group.sort_values("window")
            native = pd.read_csv(z.open("A_DeviceMotion_data/"+name),usecols=raw_cols)[raw_cols].to_numpy()
            signal = resample_poly(native,2,5,axis=0,padtype="mean")
            indices = g.window.to_numpy()[:,None]*60+np.arange(60)
            a = signal[indices].transpose(0,2,1)
            b = g[COLS].to_numpy().reshape(-1,6,60)
            assert np.max(np.abs(a[:,3:]-b[:,3:])) < 1e-5
            for origin, value in [("MotionSense",a),("DAGHAR",b)]:
                yield name, int(g.user.iloc[0]), origin, value


def convert(z):
    return np.abs(z + np.log(G)) < np.abs(z)


def individual():
    refs, cutoff = source()
    rows = []
    for name, person, release, x in paired_windows():
        for view in VIEWS:
            a,g = log_signals(x,view)
            residual = np.median(a-g)-refs[view]
            decision = convert(residual)
            segments = [convert(np.median(s)-refs[view]) for s in np.array_split(a-g,4)]
            rows.append(dict(record=name,person=person,release=release,windows=len(x),view=view,
                             residual=residual,gyro=np.median(g),low=np.median(g)<=cutoff,
                             convert=decision,agreement=np.mean(segments==decision),
                             distance=abs(residual+decision*np.log(G))))
    out = pd.DataFrame(rows)
    old = pd.read_csv(ROOT/"studies/codex7_20261201/release_audit/published_pairs.csv")
    chk = out[out.view=="original"].merge(old,on=["record","release"],validate="one_to_one")
    assert len(chk)==150 and (chk.convert==chk.paired).all()
    return out


def peer_branch(d, groups):
    # Exclude both versions of target. Only opaque IDs, gyro and observed signal scores are used.
    result = d.copy()
    for i in d.index[d.low]:
        eligible = (groups==groups.at[i]) & (d.physical_id != d.at[i,"physical_id"])
        donors = d[eligible].sort_values(["gyro","ticket"],ascending=[False,True]).head(3)
        if donors.empty or donors.low.all():
            continue
        residual = donors.residual.median()
        decision = convert(residual)
        result.loc[i,["convert","agreement","distance","borrowed"]] = [
            decision,(donors.convert==decision).mean(),abs(residual+decision*np.log(G)),True]
        result.at[i,"donors"] = ",".join(donors.index.astype(str))
    return result


def rank_methods(d):
    local=d.copy()
    local["borrowed"]=False
    local["donors"]=""
    defer=local.copy()
    defer.loc[defer.low,"agreement"]-=2
    dictionary=local.copy()
    # Lookup is authorized only in the explicitly unblinded metadata baseline.
    dictionary["convert"]=dictionary.release.map({"DAGHAR":False, "MotionSense":True})
    dictionary["agreement"]=1.
    dictionary["distance"]=0.
    branches={"individual":local,"low_last":defer,"peers":peer_branch(local,local.batch),
              "merged_peers":peer_branch(local,local.person),"dictionary":dictionary}
    for label, frame in branches.items():
        sorted_rows=frame.sort_values(["agreement","distance","ticket"],ascending=[False,True,True]).copy()
        sorted_rows["method"]=label
        sorted_rows["rank"]=np.arange(len(sorted_rows))+1
        yield sorted_rows


def main():
    raw = individual()
    keys=raw[["record","person","release"]].drop_duplicates().sort_values(["record","release"])
    keys["ticket"]=np.random.default_rng(917).permutation(len(keys))
    keys["batch"]=keys.groupby(["person","release"]).ngroup()
    keys["physical_id"]=keys.groupby("record").ngroup()
    data=raw.merge(keys,validate="many_to_one")
    all_rows=[]
    for view,part in data.groupby("view"):
        part=part.set_index("ticket",drop=False)
        part.index.name="id"
        all_rows.extend(rank_methods(part))
    scores=pd.concat(all_rows,ignore_index=True)
    scores["true_g"]=scores.release.eq("MotionSense")
    scores["wrong"]=scores.convert != scores.true_g
    assert len(scores)==150*2*5
    scores.to_csv(HERE/"decisions.csv.gz",index=False)
    summary=[]
    people=[]
    comparisons=[]
    for budget in BUDGETS:
        selected=scores.assign(auto=scores["rank"]<=budget)
        for (view,method),rows in selected.groupby(["view","method"]):
            q=rows[rows.auto]
            summary.append(dict(budget=budget,view=view,method=method,
                                automatic=len(q),si_enlarged=(q.wrong&~q.true_g).sum(),
                                missed_g=(q.wrong&q.true_g).sum(),wrong=q.wrong.sum(),
                                individual_low=rows.low.sum(),borrowed=q.borrowed.sum()))
            for person,sub in rows.groupby("person"):
                people.append(dict(budget=budget,view=view,method=method,person=person,
                                   automatic=sub.auto.sum(),wrong=(sub.auto&sub.wrong).sum()))
            for refview,refmethod in [("original",method),(view,"individual"),("original","individual")]:
                if (refview,refmethod)==(view,method):
                    continue
                baseline=selected[(selected.view==refview)&(selected.method==refmethod)].set_index("ticket")
                r=rows.set_index("ticket").loc[baseline.index]
                common=baseline.auto&r.auto
                corrected=(common&baseline.wrong&~r.wrong).sum()
                damaged=(common&~baseline.wrong&r.wrong).sum()
                left=(baseline.auto&~r.auto&baseline.wrong).sum()
                entered=(~baseline.auto&r.auto&r.wrong).sum()
                saved=int((baseline.auto&baseline.wrong).sum()-(r.auto&r.wrong).sum())
                assert corrected-damaged+left-entered==saved
                comparisons.append(dict(budget=budget,view=view,method=method,
                       baseline_view=refview,baseline_method=refmethod,
                       common_auto=common.sum(),corrected=corrected,damaged=damaged,
                       left_auto_errors=left,entered_auto_errors=entered,net_saved=saved))
    table=pd.DataFrame(summary)
    assert table.automatic.eq(table.budget).all()
    table.to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(comparisons).drop_duplicates().to_csv(HERE/"paired_effects.csv",index=False)
    pd.DataFrame(people).to_csv(HERE/"people.csv",index=False)
    print(table.pivot(index=["budget","view"],columns="method",values="wrong").to_string())


if __name__=="__main__":
    main()
