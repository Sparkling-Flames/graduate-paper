"""Paired group bootstrap conditional on fitted models, with seed then mapping means."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

OUT=Path(__file__).resolve().parent


def thesis_table():
    means=pd.read_csv(OUT/"mean_scores.csv")
    table=means[means.source.eq("rlvs_full") & means.rule.eq("deployed")].copy()
    counts=pd.read_csv(OUT/"paired_intervals.csv").query("source=='rlvs_full'")[["target","clips","groups"]].drop_duplicates()
    table=table.merge(counts,on="target",validate="many_to_one")
    assert set(table.method)=={"ce","ls","kd","shuffled"} and len(table)==12
    table.rename(columns={"f1":"macro_f1","rho":"mean_within_class_teacher_spearman"}).to_csv(OUT/"thesis_results.csv",index=False)


def macro(conf):
    tn,fp,fn,tp=conf.T
    return .5*(2*tp/np.maximum(2*tp+fp+fn,1)+2*tn/np.maximum(2*tn+fp+fn,1))


def main():
    data=pd.read_csv(OUT/"predictions.csv.gz")
    scores=pd.read_csv(OUT/"scores.csv")
    scores["method"]=scores.run.str.rsplit("_",n=1).str[0].str.replace(r"^shuffle\d+$","shuffled",regex=True)
    metrics=["f1","auc","rho","nll","recall0","recall1"]
    scores.groupby(["source","target","rule","method"])[metrics].mean().to_csv(OUT/"mean_scores.csv")
    settings=json.loads((OUT/"stop_rule.json").read_text())
    results=[]
    for (source,target),g in data.groupby(["source","target"]):
        clips=g[["clip","label","group"]].drop_duplicates().set_index("clip").sort_index()
        assert clips.index.is_unique
        _,idx=np.unique(clips.group,return_inverse=True)
        ng=idx.max()+1
        y=clips.label.to_numpy()
        rng=np.random.default_rng(1121309)
        w=rng.multinomial(ng,np.ones(ng)/ng,2000)
        keep=(w@np.bincount(idx[y==1],minlength=ng)>0)&(w@np.bincount(idx[y==0],minlength=ng)>0)
        w=np.vstack([np.ones(ng),w[keep]])
        by={}
        for (run,rule,fold),sub in g.groupby(["run","rule","fold"]):
            sub=sub.set_index("clip").loc[clips.index]
            assert len(sub)==len(y) and sub.index.is_unique
            pred=sub.prediction.to_numpy()
            cm=np.bincount(4*idx+2*y+pred,minlength=ng*4).reshape(ng,4)
            p=np.clip(sub.p_positive.to_numpy(),1e-15,1-1e-15)
            loss= -np.where(y==1,np.log(p),np.log1p(-p))
            nll=w@np.bincount(idx,weights=loss,minlength=ng)/(w@np.bincount(idx,minlength=ng))
            method=run.rsplit("_",1)[0] if run!="teacher" else run
            if method.startswith("shuffle"):
                method="shuffled"
            by.setdefault((method,rule),[]).append(np.stack([macro(w@cm),nll]))
        avg={k:np.mean(v,axis=0) for k,v in by.items()}
        variant=settings[source]["variant"]
        deployed="ce" if variant=="refresh_bn" else variant
        comparisons=[((deployed,"deployed"),("ce","last30")),((deployed,"deployed"),("ce","val")),
                     (("narrow","last30"),("ce","last30"))]
        if source=="rlvs_full":
            comparisons.extend([(("kd","deployed"),(m,"deployed")) for m in ("shuffled","ls",deployed)])
        for a,b in comparisons:
            dif=avg[a]-avg[b]
            for metric,row in zip(["macro_f1_pp","nll"],dif):
                if metric=="macro_f1_pp": row=row*100
                lo,hi=np.quantile(row[1:],[.025,.975])
                results.append(dict(source=source,target=target,clips=len(clips),groups=ng,draws=len(w)-1,
                                    left="/".join(a),right="/".join(b),metric=metric,
                                    delta=row[0],low95=lo,high95=hi))
    pd.DataFrame(results).to_csv(OUT/"paired_intervals.csv",index=False)
    thesis_table()

if __name__=="__main__":
    main()
