"""Grouped development, paired controls, then one locked evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from prepare import DATA
from train import SEEDS, TEACHER_SEED, Model, fit, f1_nll, predict, write_json

GRID = (5,10,15,20,30)
SOURCES = ("rlvs_full","owf")
MAPS = (11231,11232,11233)


def get_data(source, fold):
    m = pd.read_csv(OUT/"manifest.csv")
    rows = m[m.dataset.eq(source) & m.fold.ge(0)]
    train = rows[rows.fold.ne(fold)]
    val = rows[rows.fold.eq(fold)]
    assert set(train.group).isdisjoint(val.group)
    raw = np.load(DATA/f"{source}_rgb.npy",mmap_mode="r")
    tensors = []
    for part in (train,val):
        tensors.extend([torch.from_numpy(raw[part["index"].to_numpy()]).cuda(),torch.tensor(part.label.to_numpy())])
    return train,tensors


def network(folder, filename):
    meta = json.loads((folder/"done.json").read_text())
    model = Model(meta["width"]).to(device="cuda",memory_format=torch.channels_last_3d)
    model.load_state_dict(torch.load(folder/filename,weights_only=True,map_location="cpu"))
    return model


def development():
    for source in SOURCES:
        for fold in range(4):
            _, args = get_data(source,fold)
            base = OUT/source/str(fold)
            for seed in SEEDS:
                fit(base/f"ce_{seed}","ce",seed,*args,save_epochs=GRID)
            fit(base/"teacher","teacher",TEACHER_SEED,*args,save_epochs=GRID)
            for variant, width, rate in [("narrow",4,.001),("lower_lr",8,.0003)]:
                for seed in SEEDS:
                    fit(base/f"{variant}_{seed}","ce",seed,*args,width_override=width,
                        learning_rate=rate,save_epochs=GRID)
    curves = []
    for p in OUT.glob("*/*/*/curves.csv"):
        source, fold, run, _ = p.relative_to(OUT).parts
        if run=="teacher" or run.startswith(("ce_","lower_lr_","narrow_")):
            method = run.rsplit("_",1)[0] if run!="teacher" else run
            curves.append(pd.read_csv(p).assign(source=source,fold=int(fold),variant=method,run=run))
    c = pd.concat(curves)
    c.to_csv(OUT/"development_curves.csv",index=False)
    means = c[c.epoch.isin(GRID)].groupby(["source","variant","epoch"]).mean(numeric_only=True).reset_index()
    means.to_csv(OUT/"development_grid.csv",index=False)
    selection = {}
    for source in SOURCES:
        ref=means[means.source.eq(source)&means.variant.eq("ce")]
        choice=ref.sort_values(["val_f1","val_nll","epoch"],ascending=[False,True,True]).iloc[0]
        selection[source]=int(choice.epoch)
    write_json(OUT/"selected_epochs.json",selection)


def distillation():
    source = "rlvs_full"
    policy = json.loads((OUT/"stop_rule.json").read_text())[source]
    epoch = policy["epoch"]
    options = dict(epochs=epoch,save_epochs=(epoch,),learning_rate=.0003 if policy["variant"]=="lower_lr" else .001,
                   head_dropout=.2 if policy["variant"]=="dropout" else 0.)
    for fold in range(4):
        rows,args = get_data(source,fold)
        base = OUT/source/str(fold)
        teacher = network(base/"teacher","best.pt")
        logits = torch.stack([predict(teacher,args[0]),predict(teacher,args[0].flip([3]))],dim=1).cuda()
        donors = {}
        for k in MAPS:
            rng=np.random.default_rng(k)
            donor=np.arange(len(rows))
            for label in (0,1):
                ids=rng.permutation(np.flatnonzero(rows.label.to_numpy()==label))
                donor[ids]=np.roll(ids,1)
            assert np.all(donor!=np.arange(len(rows))) and len(set(donor))==len(rows)
            donors[k]=donor
        pd.DataFrame({"clip":rows["clip"].to_numpy(),**{str(k):rows["clip"].to_numpy()[d] for k,d in donors.items()}}).to_csv(base/"donors.csv",index=False)
        for seed in SEEDS:
            for method,targets in [("ls",None),("kd",logits)]:
                fit(base/f"{method}_{seed}",method,seed,*args,targets,**options)
            for k,donor in donors.items():
                fit(base/f"shuffle{k}_{seed}","kd",seed,*args,logits[donor],**options)

    from stopping import refresh_bn
    frozen=[]
    for src, policy in json.loads((OUT/"stop_rule.json").read_text()).items():
        variant=policy["variant"]
        prefix="ce" if variant=="refresh_bn" else variant
        methods=[prefix] if src=="owf" else [prefix,"ls","kd",*[f"shuffle{k}" for k in MAPS]]
        for fold in range(4):
            _,args=get_data(src,fold)
            for method in methods:
                for seed in SEEDS:
                    folder=OUT/src/str(fold)/f"{method}_{seed}"
                    filename=f"epoch_{policy['epoch']}.pt"
                    if variant=="refresh_bn":
                        model=refresh_bn(network(folder,filename),args[0])
                        filename="train_bn.pt"
                        torch.save(model.state_dict(),folder/filename)
                    frozen.append(dict(source=src,fold=fold,run=folder.name,file=filename,epoch=policy["epoch"]))
    pd.DataFrame(frozen).to_csv(OUT/"frozen_weights.csv",index=False)


def evaluate():
    choices=json.loads((OUT/"selected_epochs.json").read_text())
    frozen=pd.read_csv(OUT/"frozen_weights.csv").set_index(["source","fold","run"]).file
    manifest=pd.read_csv(OUT/"manifest.csv")
    scores,preds=[],[]
    for source in SOURCES:
        parts={"internal":manifest[manifest.dataset.eq(source)&manifest.fold.eq(-1)]}
        if source=="rlvs_full":
            parts["owf_external"]=manifest[manifest.dataset.eq("owf")&manifest.split.isin(["train","val","test"])]
            parts["hockey_external"]=manifest[manifest.dataset.eq("hockey")&manifest.split.eq("test")]
        for target,part in parts.items():
            raw=np.load(DATA/f"{part.dataset.iloc[0]}_rgb.npy",mmap_mode="r")
            x=torch.from_numpy(raw[part["index"].to_numpy()]).cuda()
            y=torch.tensor(part.label.to_numpy())
            assert set(part.group).isdisjoint(manifest[manifest.dataset.eq(source)&manifest.fold.ge(0)].group)
            for fold in range(4):
                base=OUT/source/str(fold)
                teacher=predict(network(base/"teacher","best.pt"),x).double().softmax(1)[:,1].numpy()
                for folder in sorted(base.iterdir()):
                    if not folder.is_dir(): continue
                    run=folder.name
                    versions=[("val","best.pt")]
                    if run.startswith(("ce_","lower_lr_","narrow_","dropout_")):
                        versions += [("initial_grid",f"epoch_{choices[source]}.pt"),("last30","last.pt")]
                    if (source,fold,run) in frozen.index:
                        versions.append(("deployed",frozen.at[(source,fold,run)]))
                    for rule,filename in versions:
                        logits=predict(network(folder,filename),x)
                        p=logits.double().softmax(1)[:,1].numpy()
                        labels=y.numpy()
                        f1,nll=f1_nll(logits,y)
                        pred=logits.argmax(1).numpy()
                        rho=np.mean([spearmanr(teacher[labels==l],p[labels==l]).statistic for l in (0,1)])
                        key=dict(source=source,target=target,fold=fold,run=run,rule=rule)
                        scores.append(dict(**key,f1=f1,nll=nll,auc=roc_auc_score(labels,p),rho=rho,
                                           recall0=(pred[labels==0]==0).mean(),recall1=(pred[labels==1]==1).mean()))
                        preds.append(part[["clip","label","group"]].assign(**key,p_positive=p,prediction=pred))
    pd.DataFrame(scores).to_csv(OUT/"scores.csv",index=False)
    pd.concat(preds).to_csv(OUT/"predictions.csv.gz",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["development","distillation","evaluate"])
    stage=parser.parse_args().stage
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    {"development":development,"distillation":distillation,"evaluate":evaluate}[stage]()
