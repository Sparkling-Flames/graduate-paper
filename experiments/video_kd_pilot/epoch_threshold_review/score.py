"""Operating-point and epoch sensitivity; target-supervised calibration is a separate task."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

HERE=Path(__file__).resolve().parent
ORIG=HERE.parent/"grouped_v2"


def threshold(y,p):
    # Exact attainable boundaries, tied scores kept together; prefer the nearest to 0.5.
    order=np.argsort(p)[::-1]
    s=p[order]
    n=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
    tp=np.r_[0,np.cumsum(y[order])][n]
    fp=n-tp
    fn=y.sum()-tp
    tn=len(y)-y.sum()-fp
    f=.5*(2*tp/np.maximum(1,2*tp+fp+fn)+2*tn/np.maximum(1,2*tn+fp+fn))
    cut=np.r_[np.nextafter(s[0],np.inf),s[n[1:]-1]]
    best=np.flatnonzero(f==f.max())
    return cut[best[np.argmin(abs(cut[best]-.5))]]


def target_folds():
    m=pd.read_csv(ORIG/"manifest.csv").query("dataset=='owf' and split in ['train','val','test']").copy()
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=1121206)
    for i,(_,te) in enumerate(cv.split(m,m.label,m.group)):
        m.loc[m.index[te],"cal_fold"]=i
    assert m.groupby("group").cal_fold.nunique().eq(1).all()
    return m.set_index("clip").cal_fold


def evaluate_frame(d,cal,teacher):
    source_val=d[d.target.eq("val")]
    cutsource=threshold(source_val.label.to_numpy(),source_val.p.to_numpy()) if len(source_val) else None
    rows=[]
    for target,g in d[d.target.ne("val")].groupby("target"):
        p=g.p.to_numpy();y=g.label.to_numpy()
        # Original argmax maps a tie to class zero.
        decisions={"default":(p>.5,.5)}
        if cutsource is not None:
            decisions["source_val"]=(p>=cutsource,cutsource)
        if target=="owf":
            ix=cal.loc[g["clip"]].to_numpy()
            out=np.empty(len(g),bool);cutoffs=[]
            for f in range(5):
                train=ix!=f
                cut=threshold(y[train],p[train])
                out[~train]=p[~train]>=cut
                cutoffs.append(cut)
            decisions["target_crossfit"]=(out,np.median(cutoffs))
        ref=teacher.loc[list(zip(np.repeat(g.fold.iloc[0],len(g)),g["clip"]))].to_numpy()
        rho=np.mean([pd.Series(p[y==k]).corr(pd.Series(ref[y==k]),method="spearman") for k in (0,1)])
        for name,(pred,cut) in decisions.items():
            rows.append(dict(target=target,threshold_rule=name,threshold=cut,f1=100*f1_score(y,pred,average="macro"),
                             auc=roc_auc_score(y,p),rho=rho,r0=(~pred[y==0]).mean(),r1=pred[y==1].mean(),
                             median_positive=np.median(p[y==1]),median_negative=np.median(p[y==0])))
    return rows


def review(full=True):
    orig=pd.read_csv(ORIG/"predictions.csv.gz").query("source=='rlvs_full' and target in ['internal','owf_external']")
    teacher=orig.query("run=='teacher' and rule=='val'").set_index(["fold","clip"]).p_positive
    base=orig.query("rule=='deployed'").rename(columns={"p_positive":"p"})
    base["target"]=base.target.replace({"owf_external":"owf"})
    base[["method","seed"]]=base.run.str.rsplit("_",n=1,expand=True)
    base["seed"]=base.seed.astype(int)
    if full:
        paths=list((HERE/"fits").glob("*/*/evaluation.csv.gz"))
        assert len(paths)==72
        scores=pd.concat([pd.read_csv(p) for p in paths])
        keys=["fold","seed","method","clip"]
        overlap=scores.query("rule=='fixed15' and target!='val'").merge(base[keys+["p"]],on=keys,validate="one_to_one")
        assert len(overlap)==len(base)
        worst=float((overlap.p_x-overlap.p_y).abs().max())
        print("max probability difference vs original fixed15",worst,flush=True)
        assert worst<1e-7
    else:
        scores=base.assign(epoch=15,rule="fixed15")
    cal=target_folds()
    out=[]
    for (fold,seed,method,rule),sub in scores.groupby(["fold","seed","method","rule"]):
        for record in evaluate_frame(sub,cal,teacher):
            out.append(dict(fold=fold,seed=seed,method=method,rule=rule,epoch=sub.epoch.iloc[0],**record))
    results=pd.DataFrame(out)
    name="extended" if full else "original"
    results.to_csv(HERE/f"{name}_scores.csv",index=False)
    results["method"]=results.method.str.replace(r"^shuffle\d+$","shuffled",regex=True)
    means=results.groupby(["rule","method","target","threshold_rule"]).mean(numeric_only=True)
    means.to_csv(HERE/f"{name}_means.csv")

if __name__=="__main__":
    import sys
    review("--original" not in sys.argv)
