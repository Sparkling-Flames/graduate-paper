"""Development-only temperature intervention using the original training process."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pretrained_teacher"))
from teacher import ROOT, OUT, OLD, SEEDS
from extend import GRID, fit, network, get_data, refresh_bn, predict, f1_nll
from run_cnn import CONFIG

TEMPERATURES=(1,2,4,8)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    teacher=pd.read_csv(ROOT/"teacher_logits.csv.gz")
    manifest=pd.read_csv(OUT/"manifest.csv").query("dataset=='rlvs_full' and fold>=0")
    records=[]
    softness=[]
    for fold in range(4):
        rows,args=get_data("rlvs_full",fold)
        x,y,v,vy=args
        val=manifest.query("fold==@fold")
        scores=teacher.query("fold==@fold").set_index("clip")
        train=scores.loc[rows["clip"]]
        assert (train.clip_fold.ge(0)&train.clip_fold.ne(fold)).all()
        raw=train[["raw","flip"]].to_numpy()
        margins=torch.tensor(raw,device="cuda",dtype=torch.float32)
        hints=torch.stack([-margins/2,margins/2],dim=-1)
        for t in TEMPERATURES:
            qt=expit((2*train.label.to_numpy()[:,None]-1)*raw/t)
            softness.append(dict(fold=fold,T=t,median_true_p=np.median(qt),over95=(qt>.95).mean()))
        for seed in SEEDS:
            ce_path=OLD/"fits"/str(fold)/f"ce_{seed}"
            ce_saved=pd.read_csv(ce_path/"evaluation.csv.gz").query("target=='val' and rule=='independent'")
            ce30=refresh_bn(network(ce_path,"epoch_30.pt"),x)
            baseline={"fixed30":predict(ce30,v).double().softmax(1)[:,1].numpy(),
                      "selected":ce_saved.set_index("clip").loc[val["clip"],"p"].to_numpy()}
            for t in TEMPERATURES:
                # loss_terms reads this configuration in the current process for both logits and T².
                CONFIG["kd_temperature"]=float(t)
                path=ROOT/"fits"/str(fold)/f"kd_{seed}" if t==2 else HERE/"fits"/f"T{t}"/str(fold)/f"kd_{seed}"
                if t!=2:
                    fit(path,"kd",seed,*args,hints,epochs=60,save_epochs=GRID)
                curve=[]
                probs={}
                for e in GRID:
                    model=refresh_bn(network(path,f"epoch_{e}.pt"),x)
                    logits=predict(model,v)
                    f1,nll=f1_nll(logits,vy)
                    probs[e]=logits.double().softmax(1)[:,1].numpy()
                    curve.append(dict(epoch=e,f1=f1,nll=nll))
                curve=pd.DataFrame(curve)
                best=int(curve.sort_values(["f1","nll","epoch"],ascending=[False,True,True]).iloc[0].epoch)
                if t==2:
                    prior=pd.read_csv(path/"evaluation.csv.gz").query("target=='val'").set_index("clip").loc[val["clip"]]
                    assert prior.epoch.eq(best).all() and np.allclose(prior.p,probs[best],atol=1e-12,rtol=0)
                else:
                    curve.to_csv(path/"development.csv",index=False)
                for rule,e in [("fixed30",30),("selected",best)]:
                    records.append(val[["clip","group","label"]].assign(fold=fold,seed=seed,T=t,rule=rule,
                        epoch=e,p=probs[e],ce=baseline[rule],teacher=scores.loc[val["clip"],"raw"].to_numpy()))
    data=pd.concat(records)
    data.to_csv(HERE/"development_predictions.csv.gz",index=False)
    pd.DataFrame(softness).to_csv(HERE/"softness.csv",index=False)
    summarize(data)


def summarize(data):
    from sklearn.metrics import f1_score
    hit=data.p.gt(.5).eq(data.label)
    ce=data.ce.gt(.5).eq(data.label)
    teacher=data.teacher.gt(0).eq(data.label)
    d=data.assign(fixed=hit&~ce,added=~hit&ce,opportunity=~ce&teacher,
                  recovered=hit&~ce&teacher,net=hit.astype(int)-ce.astype(int))
    counts=["fixed","added","net","opportunity","recovered"]
    by_seed=d.groupby(["rule","T","seed"])[counts].sum()
    by_seed.to_csv(HERE/"counts_by_seed.csv")
    metrics=[]
    for (rule,t,seed,fold),g in d.groupby(["rule","T","seed","fold"]):
        metrics.append(dict(rule=rule,T=t,seed=seed,fold=fold,epoch=g.epoch.iloc[0],
                            f1=100*f1_score(g.label,g.p>.5,average="macro"),auc=roc_auc_score(g.label,g.p),
                            ce_f1=100*f1_score(g.label,g.ce>.5,average="macro")))
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(HERE/"fold_scores.csv",index=False)
    means=by_seed.groupby(["rule","T"]).mean().join(metrics.groupby(["rule","T"])[["epoch","f1","auc","ce_f1"]].mean())
    means.to_csv(HERE/"means.csv")
    intervals=[]
    for rule,part in d.groupby("rule"):
        groups=part.groupby(["group","T"]).net.sum().unstack()/len(SEEDS)
        assert len(groups)==80
        w=np.random.default_rng(1121206).multinomial(80,np.full(80,1/80),3000)
        sizes=part.drop_duplicates("clip").groupby("group").size().loc[groups.index].to_numpy()
        for t in TEMPERATURES:
            diff=(groups[t]-groups[2]).to_numpy()
            # Percentage point difference in correct decisions; normalize each resampled cohort.
            samples=100*(w@diff)/(w@sizes)
            lo,hi=np.quantile(samples,[.025,.975])
            intervals.append(dict(rule=rule,T=t,net_accuracy_pp_vs_T2=100*diff.sum()/sizes.sum(),lo=lo,hi=hi))
    pd.DataFrame(intervals).to_csv(HERE/"paired_net_intervals.csv",index=False)
    print(means.round(3))

if __name__=="__main__":
    main()
