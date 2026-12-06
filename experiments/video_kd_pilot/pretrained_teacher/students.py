"""Paired students with Kinetics teacher targets and independently chosen checkpoints."""
import os
import numpy as np
import pandas as pd
import torch
from teacher import ROOT, OUT, DATA, OLD, SEEDS
from extend import MAPS, GRID, get_data, fit, refresh_bn, network, predict, f1_nll


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    m=pd.read_csv(OUT/"manifest.csv").query("dataset=='rlvs_full'")
    held=m.query("fold==-1")
    pixels=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    held_x=torch.from_numpy(pixels[held["index"].to_numpy()]).cuda()
    teachers=pd.read_csv(ROOT/"teacher_logits.csv.gz")
    for fold in range(4):
        rows,args=get_data("rlvs_full",fold)
        x,y,v,vy=args
        val=m.query("fold==@fold")
        clip_ids=pd.Index(rows["clip"])
        by_clip=teachers.query("fold==@fold").set_index("clip").loc[clip_ids]
        assert (by_clip.clip_fold.ge(0)&by_clip.clip_fold.ne(fold)).all()
        margin=torch.tensor(by_clip[["raw","flip"]].to_numpy(),dtype=torch.float32,device="cuda")
        hint=torch.stack([-margin/2,margin/2],dim=-1)
        targets={"kd":hint}
        donors=pd.read_csv(OUT/"rlvs_full"/str(fold)/"donors.csv").set_index("clip").loc[clip_ids]
        for k in MAPS:
            ix=clip_ids.get_indexer(donors[str(k)])
            assert sorted(ix)==list(range(len(y))) and (ix!=np.arange(len(y))).all() and torch.equal(y,y[ix])
            targets[f"shuffle{k}"]=hint[ix]
        for seed in SEEDS:
            for method,soft in targets.items():
                path=ROOT/"fits"/str(fold)/f"{method}_{seed}"
                fit(path,"kd",seed,*args,soft,epochs=60,save_epochs=GRID)
                curve=[]
                for epoch in GRID:
                    model=refresh_bn(network(path,f"epoch_{epoch}.pt"),x)
                    f1,nll=f1_nll(predict(model,v),vy)
                    curve.append(dict(epoch=epoch,val_f1=f1,val_nll=nll))
                table=pd.DataFrame(curve)
                table.to_csv(path/"development.csv",index=False)
                best=int(table.sort_values(["val_f1","val_nll","epoch"],ascending=[False,True,True]).iloc[0].epoch)
                model=refresh_bn(network(path,f"epoch_{best}.pt"),x)
                frames=[]
                for target,part,tensor in [("val",val,v),("internal",held,held_x)]:
                    p=predict(model,tensor).double().softmax(1)[:,1].numpy()
                    frames.append(part[["clip","label","group"]].assign(fold=fold,seed=seed,method=method,
                                       epoch=best,target=target,p=p))
                pd.concat(frames).to_csv(path/"evaluation.csv.gz",index=False)

if __name__=="__main__":
    main()
