"""Fixed source/target acceleration demeaning check on archived PAMAP2 batches."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
JOURNAL = ROOT / "studies/journal96"
sys.path.insert(0, str(JOURNAL))
import evaluate
from review_controls import statistics, G
from selector import fit_reference


def demean(x):
    y = np.asarray(x, dtype=float).copy()
    y[:, :3] -= y[:, :3].mean(axis=2, keepdims=True)
    return y


def table(d, group):
    q = d.copy()
    q["si"] = q.encoding.eq("SI")
    q["si_auto"] = q.si & q.auto
    q["g_auto"] = ~q.si & q.auto
    q["si_wrong"] = q.si & q.wrong
    q["g_wrong"] = ~q.si & q.wrong
    s = q.groupby(group, dropna=False).agg(submissions=("record", "size"), automatic=("auto", "sum"),
        si_automatic=("si_auto", "sum"), g_automatic=("g_auto", "sum"), si_wrong=("si_wrong", "sum"),
        g_wrong=("g_wrong", "sum"), wrong=("wrong", "sum")).reset_index()
    s["review"] = s.submissions - s.automatic
    s["coverage"] = s.automatic / s.submissions
    s["auto_error"] = s.wrong / s.automatic.replace(0, np.nan)
    return s


def main():
    source_file = ROOT / "data/journal_expansion_source/UCI/train.csv"
    cols = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    s = pd.read_csv(source_file, usecols=cols)[cols].to_numpy().reshape(-1, 6, 60)
    assert len(s) == 2420
    refs = {"archived_highpass": statistics(s)[:3], "window_demean": statistics(demean(s))[:3]}
    cutoff = np.quantile(fit_reference(s)[1], .25)
    folder = ROOT / "studies/prompt_cycle_20261130/reading/pamap_unit"
    with np.load(folder / "windows.npz") as f:
        x = f["x"].astype(float)
    roster = pd.read_csv(folder / "windows.csv.gz")
    assert len(x) == len(roster) == 864 and roster.row.is_unique
    rows, meta = [], []
    for (person, site), r in roster.groupby(["user", "device"], sort=True):
        r = r.sort_values("row")
        assert len(r) == 32 and r.random32.all()
        original = x[r.row.to_numpy()]
        gyro = float(np.median(fit_reference(original)[1]))
        record = f"PAMAP2_{person}_{site}"
        meta.append({"record": record, "person": person, "site": site, "windows": len(r),
                     "row_indices": " ".join(map(str, r.row)), "gyro_log_rms": gyro,
                     "low_motion": gyro <= cutoff, "continuity": "random32_not_continuous"})
        for view, v in (("archived_highpass", original), ("window_demean", demean(original))):
            for encoding, scale, correct in (("SI", 1., "keep"), ("g", 1/G, "convert")):
                y = v.copy()
                y[:, :3] *= scale
                for decision in evaluate.decisions(y, refs[view], encoding, correct):
                    if decision["method"] == "paired_ratio":
                        rows.append({"record": record, "person": person, "site": site, "view": view,
                                     "low_motion": gyro <= cutoff, "gyro_log_rms": gyro, **decision})
    d = pd.DataFrame(rows)
    assert len(d) == 27 * 2 * 2 * 2
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    d.to_csv(out / "decisions.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "batches.csv", index=False)
    summary = table(d, ["view", "policy", "encoding"])
    summary.to_csv(out / "forced_selective_summary.csv", index=False)
    table(d, ["view", "policy", "site", "encoding"]).to_csv(out / "by_site.csv", index=False)
    table(d, ["view", "policy", "person", "encoding"]).to_csv(out / "by_person.csv", index=False)
    forced = d[d.policy.eq("forced")].copy()
    tickets = forced[["record", "encoding"]].drop_duplicates().sort_values(["record", "encoding"])
    tickets["ticket"] = np.random.default_rng(917).permutation(len(tickets))
    forced = forced.merge(tickets, on=["record", "encoding"], validate="many_to_one")
    rankings, curves, primary = [], [], []
    for view, q in forced.groupby("view"):
        q = q.sort_values(["agree_subgroups", "distance", "ticket"], ascending=[False, True, True]).copy()
        q["rank"] = np.arange(1, len(q) + 1)
        q["primary_selected"] = q["rank"] <= 41
        rankings.append(q)
        si, err = q.encoding.eq("SI").to_numpy(), q.wrong.to_numpy()
        t = pd.DataFrame({"view": view, "k": np.arange(len(q)+1), "submissions": len(q),
            "si_automatic": np.r_[0, np.cumsum(si)], "g_automatic": np.r_[0, np.cumsum(~si)],
            "si_wrong": np.r_[0, np.cumsum(si & err)], "g_wrong": np.r_[0, np.cumsum(~si & err)]})
        t["wrong"] = t.si_wrong + t.g_wrong
        t["review"] = len(q)-t.k
        t["coverage"] = t.k/len(q)
        t["auto_error"] = t.wrong/t.k.replace(0,np.nan)
        curves.append(t)
        primary.append(t[t.k.eq(41)])
    ranking = pd.concat(rankings)
    ranking.to_csv(out / "ranked_submissions.csv", index=False)
    curve = pd.concat(curves,ignore_index=True)
    curve.to_csv(out / "risk_coverage_all_k.csv", index=False)
    pd.concat(primary).to_csv(out / "primary_coverage.csv", index=False)
    points = []
    for label, frac in [("primary_13_of_17",13/17)] + [(f"coverage_{int(p*100)}",p) for p in [.5,.6,.7,.8,.9,1.]]:
        k = int(np.floor(54*frac+.5))
        points.append(curve[curve.k.eq(k)].assign(point=label))
    pd.concat(points).to_csv(out / "working_points.csv", index=False)
    audit = {}
    old = pd.read_csv(folder / "decisions.csv")
    old = old[old.method.eq("ratio")].copy()
    old["encoding"] = np.where(old.condition.eq("native_SI"),"SI","g")
    current = forced[forced.view.eq("archived_highpass")].merge(old,
        left_on=["person","site","encoding"],right_on=["user","device","encoding"],validate="one_to_one",suffixes=("_new","_old"))
    assert len(current)==54 and current.right.eq(current.correct).all()
    audit["original_forced_decisions_reproduced"] = True
    audit["pairs"] = 27
    audit["people"] = 9
    audit["source_refs"] = {k:v.tolist() for k,v in refs.items()}
    audit["gyro_cutoff_log"] = float(cutoff)
    audit["low_motion_batches"] = int(sum(m["low_motion"] for m in meta))
    (out / "validation.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(summary.to_string(index=False))
    print(pd.concat(primary).to_string(index=False))
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
