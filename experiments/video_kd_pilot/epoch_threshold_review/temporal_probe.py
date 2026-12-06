"""Development-only paired input perturbations at two training stages; no changes to fitting."""
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from extend import HERE, SEEDS, get_data, network, refresh_bn, predict, f1_nll


def main():
    torch.set_num_threads(2)
    rows=[]
    for fold in range(4):
        _,(x,y,v,vy)=get_data("rlvs_full",fold)
        for method in ["ce","kd"]:
            for seed in SEEDS:
                for epoch in (15,60):
                    model=refresh_bn(network(HERE/"fits"/str(fold)/f"{method}_{seed}",f"epoch_{epoch}.pt"),x)
                    for view,frames in [("normal",v),("static",v[:,4:5].expand_as(v)),
                                        ("permuted",v[:,[3,0,6,2,7,1,5,4]])]:
                        logits=predict(model,frames)
                        f1,nll=f1_nll(logits,vy)
                        rows.append(dict(fold=fold,method=method,seed=seed,epoch=epoch,view=view,
                                         f1=100*f1,nll=nll,auc=roc_auc_score(vy,logits.double().softmax(1)[:,1])))
    pd.DataFrame(rows).to_csv(HERE/"temporal_probe.csv",index=False)

if __name__=="__main__":
    main()
