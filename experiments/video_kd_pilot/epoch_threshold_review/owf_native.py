"""Separate supervised OWF question: distil its own teacher, using previously frozen OWF recipe."""
import os
import numpy as np
import pandas as pd
import torch
from extend import HERE, OUT, DATA, SEEDS, MAPS, get_data, network, fit, predict, f1_nll
from sklearn.metrics import roc_auc_score


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    part=pd.read_csv(OUT/"manifest.csv").query("dataset=='owf' and fold==-1")
    rgb=np.load(DATA/"owf_rgb.npy",mmap_mode="r")
    tx=torch.from_numpy(rgb[part["index"].to_numpy()]).cuda()
    ty=torch.tensor(part.label.to_numpy())
    scores=[]; predictions=[]
    for fold in range(4):
        rows,args=get_data("owf",fold)
        base=OUT/"owf"/str(fold)
        teacher=network(base/"teacher","best.pt")
        hints=torch.stack([predict(teacher,args[0]),predict(teacher,args[0].flip([3]))],dim=1).cuda()
        conditions={"ls":None,"kd":hints}
        maps=rows[["clip","label"]].copy()
        for k in MAPS:
            rng=np.random.default_rng(k)
            donor=np.arange(len(rows))
            for label in (0,1):
                ix=rng.permutation(np.flatnonzero(rows.label.to_numpy()==label))
                donor[ix]=np.roll(ix,1)
            assert np.all(donor!=np.arange(len(rows))) and len(set(donor))==len(rows)
            conditions[f"shuffle{k}"]=hints[donor]
            maps[str(k)]=rows["clip"].to_numpy()[donor]
        for seed in SEEDS:
            models={"ce":network(base/f"dropout_{seed}","epoch_20.pt")}
            for method,targets in conditions.items():
                folder=HERE/"owf_native"/str(fold)/f"{method}_{seed}"
                fit(folder,"ls" if targets is None else "kd",seed,*args,targets,epochs=20,save_epochs=(20,),head_dropout=.2)
                models[method]=network(folder,"epoch_20.pt")
            for method,model in models.items():
                logits=predict(model,tx)
                f1,nll=f1_nll(logits,ty)
                p=logits.double().softmax(1)[:,1].numpy()
                scores.append(dict(fold=fold,seed=seed,method=method,f1=100*f1,auc=roc_auc_score(ty,p),nll=nll))
                predictions.append(part[["clip","label","group"]].assign(fold=fold,seed=seed,method=method,p=p))
        maps.to_csv(HERE/"owf_native"/str(fold)/"donors.csv",index=False)
    pd.DataFrame(scores).to_csv(HERE/"owf_native_scores.csv",index=False)
    pd.concat(predictions).to_csv(HERE/"owf_native_predictions.csv.gz",index=False)

if __name__=="__main__":
    main()
