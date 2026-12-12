"""Post-hoc midpoint splice control, paired within source person, trial, and activity."""
import numpy as np
import pandas as pd
import torch
from score_published import inputs, HERE, ZOO, hubconf


def main():
    d,x=inputs()
    rng=np.random.default_rng(613)
    pairs=[]
    for _,g in d[d.pieces==1].groupby(["user","serial","activity"]):
        ids=rng.permutation(g.index)
        pairs.extend(zip(ids[0:len(ids)-1:2],ids[1:len(ids):2]))
    pair_ids=np.asarray(pairs)
    a,b=pair_ids.T
    ids=pair_ids.ravel()
    altered=x.clone()
    altered[a,:,30:]=x[b,:,30:]
    altered[b,:,30:]=x[a,:,30:]
    assert len(set(ids))==len(ids)
    assert torch.equal(x[ids].sum(0).round(decimals=2),altered[ids].sum(0).round(decimals=2)) or torch.allclose(
        x[ids].sum(0),altered[ids].sum(0),atol=.001)
    original=pd.read_csv(HERE/"published_predictions.csv")
    out=d.loc[ids,["user","serial","activity","window","truth"]].copy()
    out["partner_index"]=ids.reshape(-1,2)[:,::-1].ravel()
    for name in hubconf.list_models(dataset="uci"):
        model=hubconf.get_model(name,head=True)
        model.load_state_dict(torch.load(ZOO/f"{name}_finetuned.ckpt",weights_only=True,map_location="cpu")["state_dict"])
        model.eval()
        with torch.inference_mode():
            pred=torch.cat([model(z).argmax(1) for z in altered[ids].split(64)]).numpy()
        out[name]=pred
        old=original.loc[ids,name].eq(out.truth)
        new=out[name].eq(out.truth)
        print(name,"unmodified",old.sum(),"swapped",new.sum(),"total",len(ids),
              "lost",sum(old&~new),"gained",sum(~old&new),flush=True)
    out.to_csv(HERE/"seam_predictions.csv",index_label="input_row")


if __name__=="__main__":
    torch.set_num_threads(4)
    main()
