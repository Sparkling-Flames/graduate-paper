"""Score single models and count paired decisions on identical clips."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from teacher import ROOT, OLD, SEEDS


def paired_intervals(data):
    clips=data[["clip","group","label"]].drop_duplicates().sort_values("clip")
    y=clips.label.to_numpy()
    _,ix=np.unique(clips.group,return_inverse=True)
    n=ix.max()+1
    assert len(clips)==209 and n==19
    w=np.random.default_rng(1121309).multinomial(n,np.ones(n)/n,2000)
    w=w[(w@np.bincount(ix[y==0],minlength=n)>0)&(w@np.bincount(ix[y==1],minlength=n)>0)]
    w=np.vstack([np.ones(n),w])
    estimates={}
    pos_group,neg_group=ix[y==1],ix[y==0]
    pair_group=n*pos_group[:,None]+neg_group[None,:]
    total_pairs=(w@np.bincount(pos_group,minlength=n))*(w@np.bincount(neg_group,minlength=n))
    for (fold,seed,name),g in data.groupby(["fold","seed","method"]):
        p=g.set_index("clip").loc[clips["clip"]].p.to_numpy()
        c=np.bincount(4*ix+2*y+(p>.5),minlength=4*n).reshape(n,4)
        tn,fp,fn,tp=(w@c).T
        f1=100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))
        key="shuffled" if name.startswith("shuffle") else name
        # Weight positive-negative pairs by the multiplicity of their two material groups.
        pos,neg=p[y==1,None],p[y==0]
        wins=(pos>neg)+0.5*(pos==neg)
        per_group=np.bincount(pair_group.ravel(),weights=wins.ravel(),minlength=n*n).reshape(n,n)
        auc=np.einsum("bi,ij,bj->b",w,per_group,w)/total_pairs
        estimates.setdefault((key,"F1_pp"),[]).append(f1)
        estimates.setdefault((key,"AUC"),[]).append(auc)
    means={k:np.mean(v,axis=0) for k,v in estimates.items()}
    rows=[]
    for a,b in [("teacher","ce"),("kd","ce"),("kd","ls"),("kd","shuffled"),("kd","old_kd")]:
        for metric in ["F1_pp","AUC"]:
            diff=means[a,metric]-means[b,metric]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            rows.append(dict(method=a,reference=b,metric=metric,delta=diff[0],lower=lo,upper=hi,valid_resamples=len(w)-1))
    return pd.DataFrame(rows)


def main():
    teacher=pd.read_csv(ROOT/"teacher_logits.csv.gz")
    signals=[]
    for fold,g in teacher.groupby("fold"):
        for split,part in [("train",g.query("clip_fold>=0 and clip_fold!=@fold")),("val",g.query("clip_fold==@fold"))]:
            label=part.label.to_numpy()
            for view in ["raw","flip"]:
                margin=part[view].to_numpy()
                truth_probability=expit((2*label-1)*margin/2)
                signals.append(dict(fold=fold,split=split,view=view,clips=len(part),
                                    f1=f1_score(label,margin>0,average="macro"),auc=roc_auc_score(label,margin),
                                    median_true_probability_T2=np.median(truth_probability),
                                    fraction_over_95_T2=np.mean(truth_probability>.95)))
    pd.DataFrame(signals).to_csv(ROOT/"teacher_signal.csv",index=False)
    base=[]
    for fold in range(4):
        for seed in SEEDS:
            for m in ["ce","ls","kd"]:
                p=pd.read_csv(OLD/"fits"/str(fold)/f"{m}_{seed}"/"evaluation.csv.gz")
                p=p.query("rule=='independent' and target in ['val','internal']").copy()
                if m=="kd":
                    p["method"]="old_kd"
                base.append(p)
    paths=list((ROOT/"fits").glob("*/*/evaluation.csv.gz"))
    assert len(paths)==48
    for fold,t in teacher.groupby("fold"):
        t=t[t.clip_fold.isin([fold,-1])].copy()
        base.append(t.assign(p=expit(t.raw),method="teacher",seed=0,
                             target=np.where(t.clip_fold==-1,"internal","val")))
    all_scores=pd.concat(base+[pd.read_csv(p) for p in paths],ignore_index=True)
    keys=["fold","target","clip"]
    ref=all_scores.query("method=='teacher'")[keys+["p"]].rename(columns={"p":"teacher_p"})
    ce=all_scores.query("method=='ce'")[keys+["seed","p"]].rename(columns={"p":"ce_p"})
    all_scores=all_scores.merge(ref,on=keys,validate="many_to_one")
    all_scores=all_scores.merge(ce,on=keys+["seed"],how="left",validate="many_to_one")
    rows=[]
    for (target,method,fold,seed),g in all_scores.groupby(["target","method","fold","seed"]):
        assert g["clip"].is_unique
        y=g.label
        pred=g.p>.5
        hit=pred.eq(y)
        t=(g.teacher_p>.5).eq(y)
        c=(g.ce_p>.5).eq(y)
        record=dict(target=target,method=method,fold=fold,seed=seed,epoch=g.epoch.iloc[0],
                    f1=100*f1_score(y,pred,average="macro"),auc=roc_auc_score(y,g.p),
                    nll=log_loss(y,g.p),recall1=pred[y==1].mean(),recall0=(~pred[y==0]).mean(),
                    rho=np.mean([s.p.corr(s.teacher_p,method="spearman") for _,s in g.groupby("label")]))
        if method!="teacher":
            assert g.ce_p.notna().all()
            record.update(teacher_can_fix=(~c&t).sum(),student_fixed_these=(~c&t&hit).sum(),
                          teacher_breaks=(c&~t).sum(),student_broke_these=(c&~t&~hit).sum(),
                          all_corrected=(~c&hit).sum(),all_introduced=(c&~hit).sum())
        rows.append(record)
    scores=pd.DataFrame(rows)
    scores.to_csv(ROOT/"scores.csv",index=False)
    scores["method"]=scores.method.str.replace(r"^shuffle\d+$","shuffled",regex=True)
    means=scores.drop(columns=["seed","fold"]).groupby(["target","method"]).mean(numeric_only=True)
    means.to_csv(ROOT/"means.csv")
    cols=["clip","label","group","target","method","seed","fold","epoch","p","ce_p","teacher_p"]
    all_scores[cols].to_csv(ROOT/"predictions.csv.gz",index=False)
    intervals=paired_intervals(all_scores.query("target=='internal'"))
    intervals.to_csv(ROOT/"paired_intervals.csv",index=False)
    for row in intervals.itertuples():
        metric="f1" if row.metric=="F1_pp" else "auc"
        assert abs(row.delta-(means.loc["internal",row.method][metric]-means.loc["internal",row.reference][metric]))<1e-8
    print(means[["f1","auc","rho","teacher_can_fix","student_fixed_these"]])
    print(intervals)

if __name__=="__main__":
    main()
