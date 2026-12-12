"""Post hoc: vary the coarse clock's alignment and audit nonunique matched thresholds."""
import numpy as np
import pandas as pd
from run import HERE,OUT,TARGETS,PEOPLE,records,prepare,train_models,curve,locked_thresholds
from turning import records as turning_records


def assess(loader,people,nt,nc,targets,out):
    boundary=nt+nc
    m=train_models(loader(people[:nt]),targets)
    cal=prepare(loader(people[nt:boundary]),m,targets)
    test=prepare(loader(people[boundary:]),m,targets)
    selected=pd.read_csv(out/"summary.csv").query("mode=='matched' and budget==12")
    rows=[]
    for phase in range(5):
        locks=locked_thresholds(curve(cal,("A",),phase)).query("budget==12")
        points=curve(test,("A",),phase)
        for row in locks.itertuples():
            ref=selected.query("rule=='A' and target==@row.target").iloc[0]
            pts=points[(points.target==row.target)&(points.fp==ref.fp)]
            hit=theta=loss=np.nan
            if len(pts):
                v=pts.assign(dist=(pts.threshold-row.threshold).abs()).sort_values(
                    ["dist","threshold"],ascending=[True,False]).iloc[0]
                hit,theta,loss=v.hits,v.threshold,v.loss
            if phase==0: assert hit==ref.hits and np.isclose(theta,ref.threshold)
            rows.append(dict(target=row.target,phase=phase,required_fp=ref.fp,hits=hit,threshold=theta,loss=loss))
    pd.DataFrame(rows).to_csv(out/"coarse_phase_check.csv",index=False)
    grid=pd.read_csv(out/"test_curve.csv.gz")
    rows=[]
    for r in selected.itertuples():
        pts=grid[(grid.target==r.target)&(grid.rule==r.rule)&(grid.fp==r.fp)]
        rows.append(dict(target=r.target,rule=r.rule,fp=r.fp,n_thresholds=len(pts),
                         min_hits=pts.hits.min(),max_hits=pts.hits.max(),selected_hits=r.hits))
    pd.DataFrame(rows).to_csv(out/"matched_threshold_range.csv",index=False)


if __name__=="__main__":
    assess(records,PEOPLE,8,4,TARGETS,OUT)
    people=np.random.default_rng(117).permutation(np.arange(1,36))
    assess(turning_records,people,12,6,("fog",),HERE/"turning_results")
