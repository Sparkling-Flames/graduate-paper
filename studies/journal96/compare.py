"""Paired recording counts, fixed operating-point sensitivity and source-holdout bounds."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def compare(folder):
    d=pd.read_csv(folder/"decisions.csv")
    main=d.query("policy=='selective'")
    pair=main.pivot(index=["record","method"],columns="encoding",values=["choice","right","auto"])
    same=pd.DataFrame(index=pair.index)
    same["both_auto"]=pair.auto.SI & pair.auto.g
    same["both_right"]=pair.right.SI & pair.right.g
    same.to_csv(folder/"paired_recording_results.csv")
    print(same.groupby("method").sum())
    truth=same.both_right.unstack()
    for baseline in ["separate_medians","acc_q75"]:
        print("A gains/losses",baseline,(truth.paired_ratio & ~truth[baseline]).sum(),
              (~truth.paired_ratio & truth[baseline]).sum())
    forced=d.query("policy=='forced'").copy()
    points=[]
    for factor in [1.5,2,3]:
        for votes in [3,4]:
            auto=(forced.distance<=np.log(factor)) & (forced.agree_subgroups>=votes)
            v=forced.assign(auto=auto,bad=auto & forced.wrong)
            points.append(v.groupby(["method","encoding"]).agg(n=("record","size"),auto=("auto","sum"),wrong=("bad","sum")).reset_index().assign(factor=factor,min_votes=votes))
    sens=pd.concat(points,ignore_index=True)
    sens.to_csv(folder/"sensitivity.csv",index=False)
    matched=main.groupby(["method","encoding"])[["auto","wrong"]].sum().sort_index()
    locked=sens.query("factor==2 and min_votes==4").set_index(["method","encoding"])[["auto","wrong"]].sort_index()
    assert np.array_equal(locked,matched)
    inv=pd.read_csv(folder/"recordings.csv")
    with_offset=main.merge(inv[["record","offset_s"]],on="record",validate="many_to_one")
    with_offset["start_group"]=np.where(with_offset.offset_s.abs()<1e-6,"first_segment","after_break")
    with_offset.groupby(["start_group","method","encoding"]).agg(
        batches=("record","size"),automatic=("auto","sum"),wrong=("wrong","sum")
    ).to_csv(folder/"by_start.csv")
    if main.record.str.startswith("trolley/").any():
        by_condition = main.assign(
            condition=np.where(main.record.str.startswith("trolley/"), "trolley", "other")
        )
        by_condition.groupby(["condition", "method", "encoding"]).agg(
            batches=("record", "size"), automatic=("auto", "sum"), wrong=("wrong", "sum")
        ).to_csv(folder/"by_condition.csv")


if __name__=="__main__":
    compare(Path(sys.argv[1]))
