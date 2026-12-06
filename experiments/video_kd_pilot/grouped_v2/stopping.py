"""Use only development folds to choose a calibrated stopping point; keep one-factor controls."""
import json
import os
import pandas as pd
import torch
from run import GRID, OUT, SOURCES, SEEDS, get_data, fit, network, predict, f1_nll, write_json


@torch.inference_mode()
def refresh_bn(model,x):
    """Exact train-view channel moments, propagated layer by layer with earlier BN fixed."""
    model.eval()
    layers=list(model.features)
    for idx, layer in enumerate(layers):
        if not isinstance(layer,torch.nn.BatchNorm3d):
            continue
        total=torch.zeros_like(layer.running_mean,dtype=torch.float64)
        squares=torch.zeros_like(total)
        count=0
        for images in x.split(32):
            for view in (images,images.flip([3])):
                z=view.permute(0,4,1,2,3).float().mul_(1/127.5).sub_(1)
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                    for op in layers[:idx]:
                        z=op(z)
                z=z.float()
                total+=z.sum((0,2,3,4)).double()
                squares+=z.square().sum((0,2,3,4)).double()
                count+=z.numel()//z.shape[1]
        mean=total/count
        layer.running_mean.copy_(mean)
        layer.running_var.copy_((squares/count-mean.square()).clamp_min(0))
    return model


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    rows=[]
    for source in SOURCES:
        for fold in range(4):
            _,args=get_data(source,fold)
            x,y,vx,vy=args
            for seed in SEEDS:
                base=OUT/source/str(fold)
                fit(base/f"dropout_{seed}","ce",seed,*args,head_dropout=.2,save_epochs=GRID)
                for variant in ("ce","dropout","lower_lr","refresh_bn"):
                    folder=base/f"{'ce' if variant=='refresh_bn' else variant}_{seed}"
                    curve=pd.read_csv(folder/"curves.csv").set_index("epoch")
                    for epoch in GRID:
                        r=curve.loc[epoch].to_dict()
                        if variant=="refresh_bn":
                            model=refresh_bn(network(folder,f"epoch_{epoch}.pt"),x)
                            vl=predict(model,vx)
                            r["val_f1"],r["val_nll"]=f1_nll(vl,vy)
                            r["train_f1"],r["train_nll"]=f1_nll(predict(model,x),y)
                            for k in (0,1):
                                r[f"val_recall_{k}"]=(vl.argmax(1)[vy==k]==k).double().mean().item()
                        rows.append(dict(source=source,fold=fold,seed=seed,variant=variant,epoch=epoch,**r))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"stopping_folds.csv",index=False)
    averages=df.groupby(["source","variant","epoch"]).mean(numeric_only=True).reset_index()
    averages.to_csv(OUT/"stopping_grid.csv",index=False)
    settings={}
    choices=json.loads((OUT/"selected_epochs.json").read_text())
    for source in SOURCES:
        group=averages[averages.source.eq(source)]
        anchor=group[group.variant.eq("ce") & group.epoch.eq(choices[source])].iloc[0]
        eligible=group[group.val_f1.ge(anchor.val_f1-.01)&group.val_recall_0.ge(anchor.val_recall_0-.05)
                       &group.val_recall_1.ge(anchor.val_recall_1-.05)]
        pick=eligible.sort_values(["val_nll","epoch","val_f1"],ascending=[True,True,False]).iloc[0]
        settings[source]={"variant":pick.variant,"epoch":int(pick.epoch)}
    write_json(OUT/"stop_rule.json",settings)

if __name__=="__main__":
    main()
