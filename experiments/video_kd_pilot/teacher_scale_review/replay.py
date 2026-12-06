"""Replay the fixed PR #2 students, then score the existing RLVS internal holdout."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT))
from train import Model

HEAD = "fdeb73d95aae5043539f9df325487957af843e17"
PREFIX = "experiments/video_kd_pilot/teacher_scale_control/"
CONDITIONS = ("CE", "C1", "scaled_C1", "C01")
KEY = ["fold","seed","clip","group","label"]


def blob(name):
    return BytesIO(subprocess.check_output(["git","cat-file","blob",f"{HEAD}:{PREFIX}{name}"], cwd=PILOT))


@torch.inference_mode()
def margins(state, frames):
    model = Model(8).to(memory_format=torch.channels_last_3d).eval()
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in model.parameters()) == 19258
    logits = torch.cat([model(batch) for batch in frames.split(32)]).double().numpy()
    return logits[:,1] - logits[:,0]


def summarize(data, split):
    scores = []
    for (condition, fold, seed), g in data.groupby(["condition","fold","seed"]):
        pred = g.p > .5
        scores.append(dict(condition=condition, fold=fold, seed=seed,
            f1=100*f1_score(g.label,pred,average="macro"), auc=roc_auc_score(g.label,g.p),
            nll=np.logaddexp(0, -(2*g.label-1)*g.margin).mean(),
            fp=(g.label.eq(0)&pred).sum(), fn=(g.label.eq(1)&~pred).sum(),
            high_errors=(pred.ne(g.label)&(np.maximum(g.p,1-g.p)>=.95)).sum()))
    scores = pd.DataFrame(scores)
    scores.to_csv(HERE/f"{split}_scores.csv",index=False)
    wide = data.pivot(index=KEY,columns="condition",values="p")
    y = wide.index.get_level_values("label")
    events = []
    for new,old in (("scaled_C1","C1"),("C01","scaled_C1"),("scaled_C1","CE"),("C1","CE"),("posthoc_C1","C1")):
        a,b = (wide[old]>.5)==y,(wide[new]>.5)==y
        for label in (0,1):
            events.append(dict(condition=new,reference=old,label=label,decisions=(y==label).sum(),
                               corrected=((y==label)&~a&b).sum(),introduced=((y==label)&a&~b).sum()))
    pd.DataFrame(events).to_csv(HERE/f"{split}_events.csv",index=False)
    print(split,scores.groupby("condition").agg(dict(f1="mean",auc="mean",nll="mean",fp="sum",fn="sum",high_errors="sum")).round(5))


def holdout_intervals(data, split="internal"):
    # One draw over the 19 material groups applies to every predictor of the same clips.
    groups = np.sort(data.group.unique())
    w = np.random.default_rng(112).multinomial(len(groups), np.full(len(groups),1/len(groups)),2000)
    clips = data.drop_duplicates("clip")
    for label in (0,1):
        n = clips[clips.label.eq(label)].groupby("group").size().reindex(groups,fill_value=0)
        w = w[(w@n)>0]
    draws = {}
    for (condition,fold,seed),g in data.groupby(["condition","fold","seed"]):
        idx = np.searchsorted(groups,g.group)
        cells = np.bincount(4*idx + 2*g.label + (g.p>.5),minlength=4*len(groups)).reshape(-1,4)
        tn,fp,fn,tp = (w@cells).T
        f1 = 100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))
        losses = np.bincount(idx,weights=np.logaddexp(0,-(2*g.label-1)*g.margin),minlength=len(groups))
        nll = (w@losses)/(tp+tn+fp+fn)
        draws.setdefault(condition,[]).append([f1,nll])
    rows=[]
    for new,old in (("scaled_C1","C1"),("C01","scaled_C1"),("scaled_C1","CE"),("C1","CE"),("posthoc_C1","C1")):
        diffs=np.mean(draws[new],axis=0)-np.mean(draws[old],axis=0)
        for metric,values in zip(("f1_pp","nll"),diffs):
            lo,hi=np.quantile(values,[.025,.975])
            rows.append(dict(condition=new,reference=old,metric=metric,lo=lo,hi=hi,valid=len(w)))
    pd.DataFrame(rows).to_csv(HERE/f"{split}_intervals.csv",index=False)


def main():
    torch.set_num_threads(2)
    rows = pd.read_csv(PILOT/"grouped_v2/manifest.csv").query("dataset=='rlvs_full'")
    dev, held = rows[rows.fold>=0], rows[rows.fold==-1]
    assert len(dev)==924 and len(held)==209 and set(dev.group).isdisjoint(held.group)
    pixels = np.load(PILOT.parents[1]/"data/video_har/rlvs_full_rgb.npy",mmap_mode="r")
    archive = pd.read_csv(blob("analysis/results/predictions_fixed30.csv.gz"),compression="gzip")
    scales = pd.read_csv(blob("targets/scales.csv")).set_index("fold").scale
    rich = pd.read_csv(PILOT/"pretrained_teacher/teacher_logits.csv.gz")
    reg = pd.read_csv(PILOT/"cloud_followup_20261206/head_targets/teacher_C0p1_training_logits.csv.gz")
    weights,errors = {},[]
    for fold in range(4):
        train, val = dev[dev.fold!=fold], dev[dev.fold==fold]
        assert set(train.group).isdisjoint(val.group)
        def mag(cache):
            v=cache[cache.fold==fold].set_index("clip").loc[train["clip"]]
            assert np.array_equal(v.label,train.label) and np.array_equal(v.clip_fold,train.fold)
            return np.abs(v[["raw","flip"]].to_numpy()).mean()
        np.testing.assert_allclose(scales[fold],mag(reg)/mag(rich),atol=1e-12,rtol=0)
        frames=torch.from_numpy(pixels[val["index"].to_numpy()])
        for condition in CONDITIONS:
            for seed in (20261121,20261122,20261123):
                state=torch.load(blob(f"fits/fold{fold}_{condition}_seed{seed}/best.pt"),map_location="cpu",weights_only=True)
                weights[condition,fold,seed]=state
                ref=archive.query("condition==@condition and fold==@fold and seed==@seed").set_index("clip").loc[val["clip"]]
                assert np.array_equal(ref["index"],val["index"]) and np.array_equal(ref.group,val.group) and np.array_equal(ref.label,val.label)
                pred=expit(margins(state,frames))
                errors.append(dict(condition=condition,fold=fold,seed=seed,clips=len(val),
                                   changed=np.sum((pred>.5)!=(ref.p.to_numpy()>.5)),max_abs=np.abs(pred-ref.p).max()))
    audit=pd.DataFrame(errors)
    audit.to_csv(HERE/"development_replay.csv",index=False)
    assert len(audit)==48 and audit.clips.sum()==11088 and audit.changed.sum()==0 and audit.max_abs.max()<1e-4
    summarize(archive,"development")

    frames=torch.from_numpy(pixels[held["index"].to_numpy()])
    preds=[]
    for (condition,fold,seed),state in weights.items():
        m=margins(state,frames)
        part=held[["clip","label","group"]].assign(fold=fold,seed=seed,condition=condition,margin=m,p=expit(m))
        preds.append(part)
        if condition=="C1":
            preds.append(part.assign(condition="posthoc_C1",margin=m*scales[fold],p=expit(m*scales[fold])))
    data=pd.concat(preds)
    data.to_csv(HERE/"internal_predictions.csv.gz",index=False)
    summarize(data,"internal")
    holdout_intervals(data)


if __name__=="__main__":
    main()
