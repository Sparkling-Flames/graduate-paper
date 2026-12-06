"""Matched teacher inputs, plus source-frozen external inference and frame perturbations."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from temperature import HERE, ROOT, OLD, OUT, SEEDS, refresh_bn, network, get_data, predict
from teacher import DATA, features
from extend import MAPS


def matched_teacher(manifest):
    m=manifest.query("dataset=='rlvs_full' and fold>=0")
    pixels=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    f=features(m,pixels=pixels)
    rich=pd.read_csv(ROOT/"teacher_logits.csv.gz")
    records=[]
    for fold in range(4):
        tr=m.fold.ne(fold)
        head=LogisticRegression(C=1,max_iter=2000).fit(f[tr].reshape(-1,512),np.repeat(m.label[tr],2))
        assert head.n_iter_.max()<2000
        val=m[~tr]
        normal=rich.query("fold==@fold").set_index("clip").loc[val["clip"],"raw"]
        _,(_,_,v,_)=get_data("rlvs_full",fold)
        old=network(OUT/"rlvs_full"/str(fold)/"teacher","best.pt")
        oldp=predict(old,v).double().softmax(1)[:,1].numpy()
        for name,p in [("R3D_16x112",expit(normal.to_numpy())),("R3D_8x64",head.predict_proba(f[~tr,0])[:,1]),
                       ("original_8x64",oldp)]:
            records.append(val[["clip","label","group","fold"]].assign(model=name,p=p))
    d=pd.concat(records)
    d.to_csv(HERE/"input_predictions.csv.gz",index=False)
    rows=[dict(model=model,fold=fold,f1=100*f1_score(g.label,g.p>.5,average="macro"),
               auc=roc_auc_score(g.label,g.p)) for (model,fold),g in d.groupby(["model","fold"])]
    pd.DataFrame(rows).to_csv(HERE/"input_scores.csv",index=False)


def external(manifest):
    targets={"owf":manifest.query("dataset=='owf' and split in ['train','val','test']"),
             "hockey":manifest.query("dataset=='hockey' and split=='test'")}
    images,teacher={},{}
    for source,part in targets.items():
        assert set(part.group).isdisjoint(manifest.query("dataset=='rlvs_full' and fold>=0").group)
        f=features(part,archive_name=source+".zip")[:,0,:]
        pixels=np.load(DATA/f"{source}_rgb.npy",mmap_mode="r")
        images[source]=torch.from_numpy(pixels[part["index"].to_numpy()]).cuda()
        for fold in range(4):
            h=np.load(ROOT/f"head_{fold}.npz")
            teacher[fold,source]=expit(f@h["coef"].ravel()+h["intercept"][0])
    records=[]
    probes=[]
    for fold in range(4):
        _,(x,_,v,vy)=get_data("rlvs_full",fold)
        for seed in SEEDS:
            for method in ["ce","ls","kd",*[f"shuffle{k}" for k in MAPS]]:
                base=OLD if method in ["ce","ls"] else ROOT
                folder=base/"fits"/str(fold)/f"{method}_{seed}"
                selected=pd.read_csv(folder/"evaluation.csv.gz").query("target=='val'")
                if base==OLD:
                    selected=selected.query("rule=='independent'")
                assert selected.epoch.nunique()==1
                epoch=int(selected.epoch.iloc[0])
                model=refresh_bn(network(folder,f"epoch_{epoch}.pt"),x)
                if method in ["ce","kd"]:
                    for view,frames in [("normal",v),("permuted",v[:,[3,0,6,2,7,1,5,4]]),
                                        ("static",v[:,4:5].expand_as(v))]:
                        p=predict(model,frames).double().softmax(1)[:,1].numpy()
                        if view=="normal":
                            assert np.allclose(p,selected.p,atol=1e-12,rtol=0)
                        probes.append(dict(fold=fold,seed=seed,method=method,view=view,
                                           f1=100*f1_score(vy,p>.5,average="macro"),auc=roc_auc_score(vy,p)))
                for source,frames in images.items():
                    p=predict(model,frames).double().softmax(1)[:,1].numpy()
                    records.append(targets[source][["clip","label","group"]].assign(source=source,fold=fold,seed=seed,
                                 method=method,epoch=epoch,p=p,teacher=teacher[fold,source]))
    pd.DataFrame(probes).to_csv(HERE/"frame_probes.csv",index=False)
    d=pd.concat(records)
    d.to_csv(HERE/"external_predictions.csv.gz",index=False)
    rows=[]
    for (source,fold,seed,method),g in d.groupby(["source","fold","seed","method"]):
        rho=np.mean([k.p.corr(k.teacher,method="spearman") for _,k in g.groupby("label")])
        rows.append(dict(source=source,fold=fold,seed=seed,method=method,rho=rho,
                         f1=100*f1_score(g.label,g.p>.5,average="macro"),auc=roc_auc_score(g.label,g.p),
                         recall1=g.loc[g.label==1,"p"].gt(.5).mean(),
                         teacher_f1=100*f1_score(g.label,g.teacher>.5,average="macro"),
                         teacher_auc=roc_auc_score(g.label,g.teacher)))
    scores=pd.DataFrame(rows)
    scores.to_csv(HERE/"external_scores.csv",index=False)
    scores["method"]=scores.method.str.replace(r"^shuffle\d+$","shuffled",regex=True)
    means=scores.drop(columns=["fold","seed"]).groupby(["source","method"]).mean()
    means.to_csv(HERE/"external_means.csv")
    print(means.round(3))

if __name__=="__main__":
    torch.set_num_threads(2)
    manifest=pd.read_csv(OUT/"manifest.csv")
    matched_teacher(manifest)
    external(manifest)
