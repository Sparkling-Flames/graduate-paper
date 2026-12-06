"""Cross training source with identical target rows, 2026-12-03.

Compare aligned KD minus within-class shuffle (primary) and KD minus LS (secondary)
on both macro-F1 and ROC-AUC. Preserve existing Hockey / RLVS splits. On the
previously opened OWF pool allocate whole class/number blocks 60/20/20 using
seed 1121204, independent of model scores. All sources use the same OWF test subset.
Reuse completed models, all three student seeds and all three exchange maps.
Source size, label definitions and fitted teachers differ. This is exploratory.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from evaluate import block_draws, macro_from_counts, prediction_rows
from prepare import RESULTS
from target_alignment.run import MAPS, PREV, SEEDS, TEACHER_SEED, frames, model_from
from train import fit, predict, train


def partitions():
    m = pd.read_csv(PREV / "manifest.csv")
    owf = m[m.dataset.eq("owf") & m.split.eq("external_test")]
    rng = np.random.default_rng(1121204)
    for label, g in owf.groupby("label"):
        blocks = rng.permutation(np.sort(g.block.unique()))
        assert len(blocks) == 30
        for split, subset in [("test",blocks[:6]),("val",blocks[6:12]),("train",blocks[12:])]:
            m.loc[g.index[g.block.isin(subset)], "split"] = split
    keep = m.split.isin(["train","val","test","new_test"])
    assert m[keep]["clip"].is_unique and m[keep].visual_group.is_unique
    assert m[keep].groupby(["dataset","label","block"]).split.nunique().eq(1).all()
    m.to_csv(OUT/"manifest.csv",index=False)
    return m


def train_shuffled(source, m, root, work=OUT):
    data = m[m.dataset.eq(source) & m.split.isin(["train","val"])]
    assert data[["split","clip","index","label"]].to_dict("records") == json.loads(
        (root/"training_membership.json").read_text())
    tr, va = (data[data.split.eq(s)].reset_index(drop=True) for s in ("train","val"))
    x, vx = frames(tr,source), frames(va,source)
    y, vy = torch.tensor(tr.label.to_numpy()), torch.tensor(va.label.to_numpy())
    teacher = model_from(root/f"teacher_{TEACHER_SEED}",24)
    logits = torch.stack([predict(teacher,x),predict(teacher,x.flip([3]))],dim=1).cuda()
    donors = []
    for key in MAPS:
        rng = np.random.default_rng(key)
        order = np.arange(len(tr))
        for label in (0,1):
            idx = rng.permutation(np.flatnonzero(tr.label==label))
            order[idx] = np.roll(idx,1)
        assert len(np.unique(order))==len(tr) and (order!=np.arange(len(tr))).all()
        assert np.array_equal(tr.label,tr.label.to_numpy()[order])
        donors.append(tr[["clip","label"]].assign(mapping=key,donor=tr["clip"].to_numpy()[order]))
        for seed in SEEDS:
            fit(work/source/str(key)/f"kd_{seed}","kd",seed,x,y,vx,vy,logits[order])
    pd.concat(donors).to_csv(work/source/"donors.csv",index=False)


def collect(m, prior, sources, work=OUT):
    sets = m[m.split.isin(["test","new_test"])].groupby("dataset")
    records = []
    for target, part in sets:
        part = part.reset_index(drop=True)
        saved = prior[prior.target.eq(target) & prior["clip"].isin(part["clip"])]
        assert len(saved)==19*len(part)
        records.append(saved)
        x = frames(part,target)
        for source, root in sources:
            runs = [("teacher",TEACHER_SEED,0)] + [(method,s,0) for s in SEEDS for method in ("ls","ce","kd")]
            runs.extend(("shuffled",s,k) for s in SEEDS for k in MAPS)
            for method,seed,k in runs:
                folder = (work/source/str(k)/f"kd_{seed}" if k else root/f"{method}_{seed}")
                done = json.loads((folder/"done.json").read_text())
                logits = predict(model_from(folder,done["width"]),x)
                records.append(prediction_rows(part,source,method,seed,"best",done["selected_epoch"],logits)
                               .assign(mapping=k))
    return pd.concat(records,ignore_index=True)


def score(pred):
    scores, comparisons, pairwise = [], [], []
    for (source,target), g in pred.groupby(["source","target"]):
        ref = g[g.method=="teacher"].set_index("clip")
        y = ref.label.to_numpy()
        pos = y==1
        block, w = block_draws(ref)
        nb = w.shape[1]
        pair_ids = nb*block[pos,None]+block[~pos][None,:]
        denom = (w@np.bincount(block[pos],minlength=nb))*(w@np.bincount(block[~pos],minlength=nb))
        by_method = {}
        for (method,seed,mapping), sub in g.groupby(["method","seed","mapping"]):
            sub = sub.set_index("clip").loc[ref.index]
            assert sub.label.equals(ref.label) and sub.index.is_unique
            p = sub.p_positive.to_numpy()
            dif = p[pos,None]-p[~pos][None,:]
            concord = (dif>0)+0.5*(dif==0)
            counts = np.bincount(pair_ids.ravel(),weights=concord.ravel(),minlength=nb**2).reshape(nb,nb)
            auc = np.r_[concord.mean(),np.sum((w@counts)*w,axis=1)/denom]
            np.testing.assert_allclose(auc[0],roc_auc_score(y,p))
            cm = np.bincount(4*block+2*y+sub.prediction.to_numpy(),minlength=4*nb).reshape(-1,4)
            f1 = 100*np.r_[macro_from_counts(cm.sum(axis=0)),macro_from_counts(w@cm)]
            by_method[method,seed,mapping] = np.stack([auc,f1])
            scores.append(dict(source=source,target=target,clips=len(y),method=method,seed=seed,
                               mapping=mapping,auc=auc[0],f1_pct=f1[0]))
        for base, keys in [("shuffled",MAPS),("ls",(0,)),("ce",(0,))]:
            deltas = []
            for seed in SEEDS:
                for k in keys:
                    delta = by_method["kd",seed,0]-by_method[base,seed,k]
                    deltas.append(delta)
                    pairwise.append(dict(source=source,target=target,baseline=base,seed=seed,mapping=k,
                                         auc_delta=delta[0,0],f1_delta_pp=delta[1,0]))
            for metric, a in zip(["auc","f1_pp"],np.mean(deltas,axis=0)):
                lo,hi = np.quantile(a[1:],[.025,.975])
                comparisons.append(dict(source=source,target=target,clips=len(y),baseline=base,
                                        metric=metric,delta=a[0],low95=lo,high95=hi))
    return pd.DataFrame(scores),pd.DataFrame(comparisons),pd.DataFrame(pairwise)


if __name__=="__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    m = partitions()
    train("owf",work=OUT)
    for source,root in [("owf",OUT/"owf"),("hockey",RESULTS/"hockey")]:
        train_shuffled(source,m,root)
    prior = pd.read_csv(OUT.parent/"target_alignment/predictions.csv").assign(source="rlvs_full")
    p = collect(m,prior,[("hockey",RESULTS/"hockey"),("owf",OUT/"owf")])
    p.to_csv(OUT/"predictions.csv",index=False)
    scores, comparisons, pairs = score(p)
    scores.to_csv(OUT/"scores.csv",index=False)
    comparisons.to_csv(OUT/"comparisons.csv",index=False)
    pairs.to_csv(OUT/"paired.csv",index=False)
    print(comparisons[comparisons.baseline=="shuffled"].round(4).to_string(index=False))
