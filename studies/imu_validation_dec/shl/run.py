"""Apply the original and centered UCI reference to the archived SHL waveforms."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parents[1]
EXTERNAL = STUDIES/"codex7_20261201/external"
sys.path[:0] = [str(EXTERNAL), str(STUDIES/"journal96")]
from records import records
from evaluate import opening, decisions, G
from review_controls import statistics


def center(x):
    y = x.copy()
    y[:, :3] -= y[:, :3].mean(axis=2, keepdims=True)
    return y


def run():
    cols = [f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
    with ZipFile(STUDIES.parent/"data/DAGHAR_standardized_v2.zip") as z:
        with z.open("standardized_view/UCI/train.csv") as f:
            train = pd.read_csv(f,usecols=cols)[cols].to_numpy().reshape(-1,6,60)
    refs = [statistics(train)[:3], statistics(center(train))[:3]]
    assert np.allclose([r[0] for r in refs],[1.3772540103365705,1.3733642313349705],rtol=0,atol=1e-10)
    rows = []
    for record in records():
        x, _, status = opening(record)
        assert status == "eligible"
        for view, v, ref in zip(("original","centered"),(x,center(x)),refs):
            for enc, scale in (("SI",1.),("g",1/G)):
                y=v.copy()
                y[:,:3]*=scale
                for row in decisions(y,ref,enc,"keep" if enc=="SI" else "convert"):
                    if row["method"]=="paired_ratio" and row["policy"]=="forced":
                        rows.append(dict(record=record["record"],person=record["person"],view=view,**row))
    d=pd.DataFrame(rows)
    keys=["record","encoding"]
    tickets=d[keys].drop_duplicates().sort_values(keys).copy()
    tickets["ticket"]=np.random.default_rng(917).permutation(len(tickets))
    d=d.merge(tickets,on=keys).sort_values(["agree_subgroups","distance","ticket"],ascending=[False,True,True])
    d["rank"]=d.groupby("view").cumcount()+1
    old=pd.read_csv(EXTERNAL/"queue/ranked_submissions.csv.gz").query("method=='paired_ratio'")
    replay=d.query("view=='original'").merge(old,on=keys,suffixes=("","_archive"),validate="one_to_one")
    assert len(replay)==72 and all(replay[c].equals(replay[c+"_archive"]) for c in ("rank","wrong","choice"))
    assert np.allclose(replay.distance,replay.distance_archive,atol=1e-12,rtol=0)
    d.to_csv(HERE/"decisions.csv",index=False)
    comp=pd.read_csv(EXTERNAL/"learned_decisions.csv").query("source=='UCI'").copy()
    comp["encoding"]=np.where(comp.g,"g","SI")
    comp["view"]="tree_"+comp.sensors
    q=pd.concat([d,comp],ignore_index=True)
    totals=[]
    for view,group in q.groupby("view"):
        for k in [55,65,68,72]:
            sel=group[group["rank"]<=k]
            totals.append((view,k,sel.encoding.eq("SI").sum(),(sel.encoding.eq("SI")&sel.wrong).sum(),(sel.encoding.eq("g")&sel.wrong).sum()))
    scores=pd.DataFrame(totals,columns=["view","auto","SI_auto","SI_enlarged","g_missed"])
    scores.to_csv(HERE/"scores.csv",index=False)
    p=d.pivot(index=["person",*keys],columns="view",values="wrong")
    p["fixed"]=p.original & ~p.centered
    p["damaged"]=~p.original & p.centered
    p.to_csv(HERE/"paired.csv")
    print(scores.to_string(index=False))
    print(p.groupby("person")[["fixed","damaged"]].sum())


if __name__=="__main__":
    run()
