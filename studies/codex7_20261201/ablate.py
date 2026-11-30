"""Post-hoc mechanism check; retain the same cross-corpus forest, committee and budget."""
import importlib.util
import numpy as np
import pandas as pd
from waveform import HERE, features, fit, load, opening, score


def main():
    data, ids = load()
    spec=importlib.util.spec_from_file_location("shl_records",HERE/"external/records.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    external,meta=[],[]
    for r in mod.records():
        x,_,status=opening(r)
        if status=="eligible":
            external.append(features(x))
            meta.append((r["record"],r["person"]))
    data["SHL"]=np.concatenate(external)
    ids["SHL"]=pd.DataFrame(meta,columns=["record","person"])
    rows=[]
    for target in ids:
        train=[v for name,v in data.items() if name not in {target,"SHL"}]
        for name,cols in [("acc_level",[0]),("gyro_only_control",[7]),("ratio_only",[14]),("two_levels_and_ratio",[0,7,14])]:
            model=fit(train,True,cols)
            q=score(model,data[target],ids[target],True,cols)
            assert len(q)==len(ids[target])*2
            q["auto"]=np.arange(len(q))<round(13/17*len(q))
            rows.append(q.assign(target=target,control=name))
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(HERE/"ablation_predictions.csv.gz",index=False)
    s=d[d.auto].copy()
    s["si_wrong"]=s.g.eq(0)&s.wrong
    s["g_wrong"]=s.g.eq(1)&s.wrong
    t=s.groupby(["target","control"])[["auto","si_wrong","g_wrong"]].sum()
    t.to_csv(HERE/"ablation.csv")
    print(t)


if __name__=="__main__":
    main()
