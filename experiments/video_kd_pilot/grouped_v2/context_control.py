"""Development-only intervention: swap in clips from validation groups, assess untouched sibling clips."""
import os
import numpy as np
import pandas as pd
import torch
from run import OUT, DATA, SOURCES, SEEDS, GRID, get_data, fit, network, predict, f1_nll


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    m=pd.read_csv(OUT/"manifest.csv")
    scores, memberships=[],[]
    for source in SOURCES:
        raw=np.load(DATA/f"{source}_rgb.npy",mmap_mode="r")
        for fold in range(4):
            train,_=get_data(source,fold)
            valid=m[m.dataset.eq(source)&m.fold.eq(fold)]
            rng=np.random.default_rng(1121300+fold)
            context_ids=[]
            for _, g in valid.groupby(["group","label"]):
                context_ids.extend(rng.choice(g.index,len(g)//2,replace=False))
            context=valid.loc[context_ids]
            query=valid.drop(index=context_ids)
            drop=[]
            for label,g in context.groupby("label"):
                drop.extend(rng.choice(train[train.label.eq(label)].index,len(g),replace=False))
            swapped=pd.concat([train.drop(index=drop),context]).sort_index()
            assert train.label.value_counts().equals(swapped.label.value_counts())
            assert set(query.index).isdisjoint(swapped.index) and (swapped.fold>=0).all()
            for role,part in [("removed",m.loc[drop]),("added",context),("query",query)]:
                memberships.append(part[["clip","group","label"]].assign(source=source,fold=fold,role=role))
            def xy(part):
                return torch.from_numpy(raw[part["index"].to_numpy()]).cuda(),torch.tensor(part.label.to_numpy())
            x,y=xy(query)
            tx,ty=xy(swapped)
            for seed in SEEDS:
                original=OUT/source/str(fold)/f"ce_{seed}"
                diagnostic=OUT/"context"/source/str(fold)/f"ce_{seed}"
                fit(diagnostic,"ce",seed,tx,ty,x,y,save_epochs=GRID)
                for name,folder in [("outside_groups",original),("with_group_neighbors",diagnostic)]:
                    for epoch in GRID:
                        logits=predict(network(folder,f"epoch_{epoch}.pt"),x)
                        f1,nll=f1_nll(logits,y)
                        scores.append(dict(source=source,fold=fold,seed=seed,policy=name,epoch=epoch,
                                           train=len(swapped),replaced=len(context),queries=len(query),f1=f1,nll=nll))
    pd.concat(memberships).to_csv(OUT/"context_membership.csv",index=False)
    pd.DataFrame(scores).to_csv(OUT/"context_scores.csv",index=False)

if __name__=="__main__":
    main()
