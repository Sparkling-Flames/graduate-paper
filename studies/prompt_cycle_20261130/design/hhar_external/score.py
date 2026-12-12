"""Frozen unit selectors applied to HHAR without using activity annotations."""
from pathlib import Path
import sys
import argparse

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
sys.path[:0] = [str(CYCLE/"experiment/unit_choice"), str(CYCLE/"argument/gyro_reference")]
from choose import classifier, official, energy, features_by_scale, G
from relative import choose_batch
from selector import fit_reference, scale_scores


def main(local_order=False):
    output = HERE / "local_order" if local_order else HERE
    torch.set_num_threads(3)
    model, layer = classifier()
    mu, sd = layer.running_mean, (layer.running_var + 1e-5).sqrt()
    _, src = official("UCI", "train")
    rms_ref = energy(src)
    gyro_ref = fit_reference(src.numpy())
    meta = pd.read_csv(output/"windows.csv.gz")
    x = torch.from_numpy(np.load(output/"windows.npz")["x"])
    assert len(meta)==len(x) and np.array_equal(meta.row, np.arange(len(x)))
    rows = []
    for batch in ("random32","first32"):
        for (u, dev), g in meta[meta[batch]].groupby(["user","device"]):
            assert len(g)==32
            arr = x[g.row.to_numpy()]
            gyro = arr[:,3:].square().mean((1,2)).sqrt().numpy()
            quiet = np.argsort(gyro, kind="stable")[:8]
            raw_norm=float(np.median(g.raw_gravity_median.to_numpy()[quiet]))
            for condition, ini, target in [("native_SI",1.,1.),("artificial_g",1/G,G)]:
                incoming = arr.clone()
                incoming[:,:3] *= ini
                gyro_scores = scale_scores(gyro_ref,incoming.numpy())
                rel,rel_scores = choose_batch(model,layer,incoming)
                losses = {"source_RMS":{},"absolute_BN":{},"gyro_64":gyro_scores,
                          "relative_BN":dict(zip((1.,G),rel_scores)),"raw_gravity":{}}
                for factor in (1.,G):
                    v = incoming.clone()
                    v[:,:3] *= factor
                    m, sq, _, _ = features_by_scale(model,layer,v)
                    mean = m.mean(0)
                    std = ((sq.mean(0)-mean.square()).clamp_min(0)+1e-5).sqrt()
                    losses["absolute_BN"][factor]=(((mean-mu).abs()/sd).mean()+(std.log()-sd.log()).abs().mean()).item()
                    losses["source_RMS"][factor]=abs(np.log(max(energy(v),1e-12)/rms_ref))
                    losses["raw_gravity"][factor]=abs(np.log(raw_norm*ini*factor/G))
                for method, scores in losses.items():
                    chosen = min(scores,key=scores.get)
                    if method=="relative_BN":
                        assert chosen==rel
                    rows.append((u,dev,batch,condition,method,raw_norm,scores[1.],scores[G],chosen,chosen==target))
    d=pd.DataFrame(rows,columns=["user","device","batch","condition","method","raw_quiet_norm","loss_1","loss_convert","chosen","correct"])
    d.to_csv(output/"decisions.csv",index=False)
    a=d.pivot(index=["user","device","batch","method"],columns="condition",values="correct").reset_index()
    a["both"]=a.native_SI & a.artificial_g
    agg=a.groupby(["batch","method"])[["native_SI","artificial_g","both"]].sum().astype(int)
    agg["groups"]=a.groupby(["batch","method"]).size()
    agg.to_csv(output/"scores.csv")
    a.groupby(["user","batch","method"])[["native_SI","artificial_g","both"]].agg(["sum","count"]).to_csv(output/"by_user.csv")
    print(agg)
    print("Quiet group gravity medians",d[d.batch.eq("random32")].raw_quiet_norm.agg(["min","median","max"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-order", action="store_true")
    with torch.inference_mode():
        main(parser.parse_args().local_order)
