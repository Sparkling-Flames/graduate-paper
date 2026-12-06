"""Refit on all 924 development clips, with a single fixed endpoint and no holdout selection."""
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from replay import HERE, PILOT, CONDITIONS, holdout_intervals, margins, summarize
sys.path.insert(0,str(PILOT/"cloud_followup_20261206/training_extension"))
from fixed_student_kd import FitConfig, fit

OUT=HERE/"full"
REPO=PILOT.parents[1]
SEEDS=(20261121,20261122,20261123)


def prepare(dev):
    with np.load(PILOT/"pretrained_teacher/features.npz") as cache:
        ix=pd.Index(cache["clips"]).get_indexer(dev["clip"])
        assert (ix>=0).all()
        features=cache["x"][ix].reshape(-1,512)
    y=np.repeat(dev.label.to_numpy(),2)
    out={}
    for name,c,tol,steps in (("C1",1.,1e-4,2000),("C01",.1,1e-8,5000)):
        head=LogisticRegression(C=c,tol=tol,max_iter=steps).fit(features,y)
        assert head.n_iter_.max()<steps
        np.savez(OUT/f"head_{name}.npz",coef=head.coef_,intercept=head.intercept_)
        out[name]=head.decision_function(features).reshape(-1,2)
    scale=np.abs(out["C01"]).mean()/np.abs(out["C1"]).mean()
    out["scaled_C1"]=scale*out["C1"]
    np.savez(OUT/"targets.npz",clips=dev["clip"].to_numpy(dtype=str),scale=scale,**out)
    print("full-development scale",scale,flush=True)


def train_one(seed,dev,pixels):
    x=torch.from_numpy(pixels[dev["index"].to_numpy()])
    y=torch.tensor(dev.label.to_numpy())
    for cond in CONDITIONS:
        kd=cond!="CE"
        hint=None
        if kd:
            with np.load(OUT/"targets.npz") as cache:
                np.testing.assert_array_equal(cache["clips"],dev["clip"])
                m=torch.tensor(cache[cond],dtype=torch.float32)
            hint=torch.stack((-m/2,m/2),dim=-1)
        config=FitConfig(epochs=30,selection_epochs=(30,),temperature=2.,ce_weight=.5 if kd else 1.,
                         logit_weight=.5 if kd else 0.,refresh_bn=True)
        # The only endpoint is fixed. Its bookkeeping metrics use training clips, never holdout labels.
        fit(REPO,OUT/f"{cond}_{seed}",seed,x,y,x,y,hint,config=config,device="cpu",
            val_rows=dev[["clip","index","group","label"]],provenance={"endpoint":"fixed30","logging_set":"train"})


def main():
    torch.set_num_threads(4)
    rows=pd.read_csv(PILOT/"grouped_v2/manifest.csv").query("dataset=='rlvs_full'")
    dev,held=rows[rows.fold>=0],rows[rows.fold==-1]
    assert len(dev)==924 and len(held)==209 and set(dev.group).isdisjoint(held.group)
    pixels=np.load(REPO/"data/video_har/rlvs_full_rgb.npy",mmap_mode="r")
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:
        train_one(int(sys.argv[1]),dev,pixels)
        return
    with threadpool_limits(limits=2):
        prepare(dev)
    def worker(seed):
        subprocess.run([sys.executable,"-B",__file__,str(seed)],check=True)
    with ThreadPoolExecutor(2) as executor:
        list(executor.map(worker,SEEDS))
    with np.load(OUT/"targets.npz") as cache:
        scale=float(cache["scale"])
    x=torch.from_numpy(pixels[held["index"].to_numpy()])
    preds=[]
    for seed in SEEDS:
        for cond in CONDITIONS:
            state=torch.load(OUT/f"{cond}_{seed}/best.pt",map_location="cpu",weights_only=True)
            m=margins(state,x)
            part=held[["clip","group","label"]].assign(fold=-1,seed=seed,condition=cond,margin=m,p=expit(m))
            preds.append(part)
            if cond=="C1":
                preds.append(part.assign(condition="posthoc_C1",margin=scale*m,p=expit(scale*m)))
    d=pd.concat(preds)
    d.to_csv(HERE/"full_internal_predictions.csv.gz",index=False)
    summarize(d,"full_internal")
    holdout_intervals(d,"full_internal")


if __name__=="__main__":
    main()
