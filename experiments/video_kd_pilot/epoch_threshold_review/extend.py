"""Retrospective longer-budget sensitivity with independent source-validation selection."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"grouped_v2"))
from run import OUT, DATA, SEEDS, MAPS, fit, network, get_data, predict, f1_nll
from stopping import refresh_bn

GRID=(5,10,15,20,30,45,60)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    manifest=pd.read_csv(OUT/"manifest.csv")
    targets={"internal":manifest.query("dataset=='rlvs_full' and fold==-1"),
             "owf":manifest.query("dataset=='owf' and split in ['train','val','test']")}
    for fold in range(4):
        old=OUT/"rlvs_full"/str(fold)
        rows,args=get_data("rlvs_full",fold)
        x,y,vx,vy=args
        teacher=network(old/"teacher","best.pt")
        hints=torch.stack([predict(teacher,x),predict(teacher,x.flip([3]))],dim=1).cuda()
        donors=pd.read_csv(old/"donors.csv").set_index("clip").loc[rows["clip"]]
        clip_index=pd.Index(rows["clip"])
        val=manifest.query("dataset=='rlvs_full' and fold==@fold")
        for seed in SEEDS:
            for method in ["ce","ls","kd",*[f"shuffle{k}" for k in MAPS]]:
                run=f"{method}_{seed}"
                folder=HERE/"fits"/str(fold)/run
                if (folder/"evaluation.csv.gz").exists(): continue
                targets_y=hints if method=="kd" else None
                if method.startswith("shuffle"):
                    idx=clip_index.get_indexer(donors[method.removeprefix("shuffle")])
                    assert (idx>=0).all() and np.array_equal(y.numpy(),y[idx].numpy())
                    targets_y=hints[idx]
                fit(folder,"kd" if targets_y is not None else method,seed,*args,targets_y,epochs=60,save_epochs=GRID)
                curves=[]; val_predictions={}
                for epoch in GRID:
                    model=refresh_bn(network(folder,f"epoch_{epoch}.pt"),x)
                    vl=predict(model,vx)
                    f1,nll=f1_nll(vl,vy)
                    curves.append(dict(epoch=epoch,val_f1=f1,val_nll=nll,auc=roc_auc_score(vy,vl.double().softmax(1)[:,1])))
                    val_predictions[epoch]=vl
                curve=pd.DataFrame(curves)
                curve.to_csv(folder/"development.csv",index=False)
                best=int(curve.sort_values(["val_f1","val_nll","epoch"],ascending=[False,True,True]).iloc[0].epoch)
                preds=[]
                for rule,epoch in [("fixed15",15),("independent",best)]:
                    model=refresh_bn(network(folder,f"epoch_{epoch}.pt"),x)
                    for target,part in {"val":val,**targets}.items():
                        if target=="val": logits=val_predictions[epoch]
                        else:
                            raw=np.load(DATA/f"{part.dataset.iloc[0]}_rgb.npy",mmap_mode="r")
                            logits=predict(model,torch.from_numpy(raw[part["index"].to_numpy()]).cuda())
                        preds.append(part[["clip","label","group"]].assign(target=target,fold=fold,seed=seed,
                                     method=method,rule=rule,epoch=epoch,p=logits.double().softmax(1)[:,1].numpy()))
                pd.concat(preds).to_csv(folder/"evaluation.csv.gz",index=False)

if __name__=="__main__":
    main()
