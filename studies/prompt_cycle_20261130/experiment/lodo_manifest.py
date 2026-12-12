"""Source-side alternatives to a name-only holdout for the two related releases."""
import numpy as np
import pandas as pd
from raw_exposure import HERE,get_views


def manifest():
    views=get_views()
    result=[]
    for source,target in [("DAGHAR-UCI","SwAV-HAPT"),("SwAV-HAPT","DAGHAR-UCI")]:
        tr=views[(views.view==source)&(views.split=="train")]
        for scope,splits in [("test",["test"]),("validation_and_test",["validation","test"])]:
            hold=views[(views.view==target)&views.split.isin(splits)]
            people=set(hold.user)
            mask={k:np.unique(np.concatenate(g.frames.to_list())) for k,g in hold.groupby("record")}
            retained={}
            for r in tr.itertuples():
                union=mask.get(r.record)
                overlap=0 if union is None else np.isin(r.frames,union).sum()
                if overlap==0:
                    retained.setdefault(r.record,[]).append(r.frames)
                result.append((target,source,scope,r.user,r.record,r.window,r.label,len(r.frames),overlap,
                               overlap==0,union is None,r.user not in people))
            for rec,frames in retained.items():
                if rec in mask:
                    assert not np.intersect1d(np.concatenate(frames),mask[rec]).size
    return pd.DataFrame(result,columns=["heldout_view","source_view","protect","source_user","source_record",
        "source_window","source_view_label","n_source_samples","n_shared_samples","keep_if_frame_disjoint",
        "keep_if_record_disjoint","keep_if_person_disjoint"])


if __name__=="__main__":
    d=manifest()
    d.to_csv(HERE/"lodo_source_manifest.csv.gz",index=False)
    summary=d.groupby(["heldout_view","source_view","protect"]).agg(source_windows=("source_window","size"),
        keep_frame=("keep_if_frame_disjoint","sum"),keep_record=("keep_if_record_disjoint","sum"),keep_person=("keep_if_person_disjoint","sum"))
    summary.to_csv(HERE/"lodo_source_counts.csv")
    print(summary.to_string())
