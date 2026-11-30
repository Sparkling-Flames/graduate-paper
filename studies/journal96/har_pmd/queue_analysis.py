"""Mixed-encoding queues, with whole-participant paired uncertainty for a fixed queue."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("paired_ratio", "separate_medians", "acc_q75")
PAIRS = [(METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2])]
POINTS = {"primary_13_of_17": Fraction(13, 17), **{f"coverage_{p}": Fraction(p, 100) for p in [50, 60, 70, 80, 90, 100]}}
KEY = ["record", "encoding"]
SEED = 917


def as_count(ratio, n):
    exact = ratio * n
    return (2 * exact.numerator + exact.denominator) // (2 * exact.denominator)


def load_inputs(folder, metadata):
    d = pd.read_csv(folder / "decisions.csv")
    inv = pd.read_csv(folder / "recordings.csv")
    forced = d[d.policy.eq("forced")].copy()
    sel = d[d.policy.eq("selective")].copy()
    eligible = inv.loc[inv.status.eq("eligible"), ["record", "offset_s"]]
    assert eligible.record.is_unique and set(eligible.record) == set(forced.record)
    assert set(forced.encoding) == {"SI", "g"} and set(forced.method) == set(METHODS)
    assert not forced.duplicated(KEY + ["method"]).any()
    assert len(forced) == 6 * len(eligible) and set(forced.auto) == {True}
    assert forced.wrong.eq((forced.encoding.eq("SI") & forced.choice.eq("convert")) |
                           (forced.encoding.eq("g") & forced.choice.eq("keep"))).all()
    assert np.isfinite(forced.distance).all() and forced.agree_subgroups.isin([0, 1, 2, 3, 4]).all()
    forced = forced.merge(eligible, on="record", validate="many_to_one")
    if metadata is not None:
        meta = pd.read_csv(metadata)
        assert meta.record.is_unique and set(eligible.record).issubset(meta.record)
        forced = forced.merge(meta[["record", "activity", "environment"]], on="record", validate="many_to_one")
        assert not forced[["activity", "environment"]].isna().any().any()
    else:
        forced["activity"] = forced["environment"] = "unknown"
    forced["start"] = np.where(forced.offset_s.abs() < 1e-6, "immediate", "after_break")
    forced["low"] = np.where(forced.low_motion, "low", "other")
    forced["stationary"] = np.where(forced.activity.eq("unknown"), "unknown",
                                    np.where(forced.activity.str.lower().eq("still"), "still", "other_activity"))
    checked = forced.merge(sel[KEY + ["method", "auto", "wrong"]], on=KEY + ["method"], suffixes=("", "_fixed"), validate="one_to_one")
    assert len(checked) == len(forced)
    assert checked.auto_fixed.eq((checked.agree_subgroups == 4) & (checked.distance <= np.log(2))).all()
    assert checked.wrong_fixed.eq(checked.wrong & checked.auto_fixed).all()
    # Assign one uniform random ticket per submission once, before any method ranking.
    # Only identifiers are used to make the random permutation insensitive to file row order.
    tickets = forced[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
    tickets["ticket"] = np.random.default_rng(SEED).permutation(len(tickets))
    return checked.merge(tickets, on=KEY, validate="many_to_one")


def ranks(frame):
    ranked = frame.sort_values(["method", "agree_subgroups", "distance", "ticket"],
                               ascending=[True, False, True, True]).copy()
    ranked["rank"] = ranked.groupby("method").cumcount() + 1
    return ranked


def count_table(frame, keys):
    x = frame.assign(si=frame.encoding.eq("SI"), g=frame.encoding.eq("g"))
    x = x.assign(si_auto=x.si & x.selected, g_auto=x.g & x.selected,
                 si_wrong=x.si & x.selected & x.wrong, g_wrong=x.g & x.selected & x.wrong)
    table = x.groupby(keys, dropna=False).agg(submissions=("record","size"), si_submissions=("si","sum"),
                                               g_submissions=("g","sum"), si_auto=("si_auto","sum"),g_auto=("g_auto","sum"),
                                               si_wrong=("si_wrong","sum"),g_wrong=("g_wrong","sum")).reset_index()
    return rates(table)


def rates(t):
    t["auto"] = t.si_auto + t.g_auto
    t["wrong"] = t.si_wrong + t.g_wrong
    t["right"] = t.auto - t.wrong
    t["review"] = t.submissions - t.auto
    t["coverage"] = t.auto / t.submissions
    t["auto_error"] = t.wrong / t.auto.replace(0, np.nan)
    t["submission_error"] = t.wrong / t.submissions
    for e in ("si","g"):
        t[f"{e}_auto_error"] = t[f"{e}_wrong"] / t[f"{e}_auto"].replace(0, np.nan)
    return t


def full_curve(ranked):
    out = []
    for method, q in ranked.groupby("method"):
        q = q.sort_values("rank")
        si, err = q.encoding.eq("SI").to_numpy(), q.wrong.to_numpy()
        arr = dict(method=method, k=np.arange(len(q)+1), submissions=len(q), si_submissions=si.sum(), g_submissions=(~si).sum())
        for name, v in [("si_auto",si),("g_auto",~si),("si_wrong",si&err),("g_wrong",~si&err)]:
            arr[name] = np.r_[0,np.cumsum(v)]
        out.append(rates(pd.DataFrame(arr)))
    return pd.concat(out,ignore_index=True)


def compare_curves(curve):
    parts, spans = [], []
    for method, base in PAIRS:
        a = curve[curve.method.eq(method)].set_index("k")
        b = curve[curve.method.eq(base)].set_index("k")
        q = pd.DataFrame({"method":method,"baseline":base,"coverage":a.coverage,
                          "errors_saved":b.wrong-a.wrong,"si_errors_saved":b.si_wrong-a.si_wrong,
                          "g_errors_saved":b.g_wrong-a.g_wrong})
        parts.append(q.reset_index())
        rules = {"no_added_g_error": q.g_errors_saved >= 0,
                 "fewer_errors_no_added_g": (q.errors_saved>0) & (q.g_errors_saved>=0),
                 "fewer_si_errors_no_added_g": (q.si_errors_saved>0) & (q.g_errors_saved>=0)}
        for name, ok in rules.items():
            indices = q.index[ok & (q.index>0)].to_numpy()
            if not len(indices):
                continue
            for segment in np.split(indices, np.flatnonzero(np.diff(indices)!=1)+1):
                first,last=int(segment[0]),int(segment[-1])
                spans.append((method,base,name,first,last,q.loc[first,"coverage"],q.loc[last,"coverage"]))
    return pd.concat(parts,ignore_index=True), pd.DataFrame(spans, columns=["method","baseline","criterion","first_k","last_k","first_coverage","last_coverage"])


def person_pairs(d):
    # Rate denominators are all submitted cases per person (including referred cases).
    # This compares harm at equal overall review capacity without treating referrals as successful predictions.
    indiv, summary = [], []
    labeled=d[d.person.notna()].copy()
    for p, x in labeled.groupby("point"):
        for scope in ("all","SI","g"):
            q = x if scope=="all" else x[x.encoding.eq(scope)]
            t = q.assign(err=q.selected & q.wrong).groupby(["person","method"]).agg(n=("record","size"),auto=("selected","sum"),wrong=("err","sum"))
            for method,base in PAIRS:
                a,b=t.xs(method,level="method"),t.xs(base,level="method")
                assert np.array_equal(a.n,b.n)
                saved=b.wrong-a.wrong
                delta=(saved/a.n).to_numpy()
                for u in a.index:
                    indiv.append((p,scope,method,base,u,a.loc[u,"n"],a.loc[u,"auto"],b.loc[u,"auto"],a.loc[u,"wrong"],b.loc[u,"wrong"],saved[u],saved[u]/a.loc[u,"n"]))
                # Re-use the same participant bootstrap draws for each method pair.
                rng=np.random.default_rng(SEED)
                means=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
                lo,hi=np.quantile(means,[.025,.975])
                summary.append((p,scope,method,base,len(delta),int((saved>0).sum()),int((saved==0).sum()),int((saved<0).sum()),int(saved.sum()),delta.mean(),lo,hi))
    return (pd.DataFrame(indiv,columns=["point","scope","method","baseline","person","n","auto_method","auto_baseline","wrong_method","wrong_baseline","saved","error_rate_reduction"]),
            pd.DataFrame(summary,columns=["point","scope","method","baseline","people","benefit","tie","harm","net_saved_known_people","equal_person_error_rate_reduction","ci95_lo","ci95_hi"]))


def run(folder, dest, metadata=None):
    frame=load_inputs(folder,metadata)
    d=ranks(frame)
    n=int(d.groupby("method").size().iloc[0])
    dest.mkdir(parents=True,exist_ok=True)
    d.to_csv(dest/"ranked_submissions.csv.gz",index=False)
    curve=full_curve(d)
    curve.to_csv(dest/"risk_coverage_all_k.csv",index=False)
    diffs,spans=compare_curves(curve)
    diffs.to_csv(dest/"paired_methods_all_k.csv",index=False)
    spans.to_csv(dest/"budget_ranges.csv",index=False)
    budgets=pd.DataFrame([{"point":name,"k":as_count(q,n)} for name,q in POINTS.items()])
    curve.merge(budgets,on="k").to_csv(dest/"working_points.csv",index=False)
    selected=pd.concat([d.assign(point="primary_13_of_17",selected=d["rank"]<=as_count(POINTS["primary_13_of_17"],n)),
                        d.assign(point="fixed_threshold",selected=d.auto_fixed),
                        d.assign(point="forced",selected=True)],ignore_index=True)
    count_table(selected,["point","method"]).to_csv(dest/"policy_counts.csv",index=False)
    record=selected.assign(error=selected.selected & selected.wrong).pivot(index=["point","method","record","person","device"],columns="encoding",values=["selected","error"])
    # pivot can hide unknown group identifiers in downstream tools; submission-level table retains every row.
    record.columns=["_".join(c) for c in record.columns]
    record.reset_index().to_csv(dest/"record_pairs.csv",index=False)
    groups=[]
    for dimension in ("person","device","activity","environment","start","low","stationary"):
        s=selected.copy()
        s["stratum"]=s[dimension].astype("string").fillna("unknown")
        table=count_table(s,["point","stratum","method"])
        groups.append(table.assign(dimension=dimension))
    pd.concat(groups,ignore_index=True).to_csv(dest/"subgroups_global_choice.csv",index=False)
    indiv,summary=person_pairs(selected)
    indiv.to_csv(dest/"person_pairs.csv",index=False)
    summary.to_csv(dest/"equal_person_bootstrap.csv",index=False)
    if metadata is not None:
        for dimension in ("activity", "low"):
            local=[]
            for _,g in d.groupby(dimension):
                ranked=ranks(g)
                m=int(ranked.groupby("method").size().iloc[0])
                subset=ranked.assign(selected=ranked["rank"]<=as_count(POINTS["primary_13_of_17"],m))
                local.append(count_table(subset,[dimension,"method"]))
            pd.concat(local,ignore_index=True).to_csv(dest/f"within_{dimension}_reallocated.csv",index=False)
    fixed=count_table(d.assign(selected=d.auto_fixed),["method"]).set_index("method")
    for name,q in d.groupby("method"):
        g=curve[curve.method.eq(name)].set_index("k")
        assert g.loc[n,"wrong"]==q.wrong.sum()
        assert np.array_equal(q.auto_fixed.to_numpy(),(q["rank"]<=fixed.loc[name,"auto"]).to_numpy())
        assert g.loc[fixed.loc[name,"auto"],"wrong"]==fixed.loc[name,"wrong"]
    return curve.merge(budgets,on="k").query("point=='primary_13_of_17'")[["method","k","si_auto","g_auto","si_wrong","g_wrong","wrong"]]


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("input",type=Path,help="evaluate.py result directory")
    ap.add_argument("output",type=Path,help="queue analysis output directory")
    ap.add_argument("--metadata",type=Path,help="published source manifest with record, activity and environment")
    args=ap.parse_args()
    print(run(args.input,args.output,args.metadata).to_string(index=False))
