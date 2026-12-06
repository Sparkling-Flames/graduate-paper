"""Paired within-class permutation ablation for the expanded RLVS teacher."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from evaluate import prediction_rows
from prepare import DATA
from train import SEEDS, TEACHER_SEED, Model, fit, predict

PREV = OUT.parent / "rlvs_expansion"
MAPS = (11231, 11232, 11233)


def frames(rows, dataset):
    rgb = np.load(DATA / f"{dataset}_rgb.npy", mmap_mode="r")
    return torch.from_numpy(rgb[rows["index"].to_numpy()]).cuda()


def model_from(folder, width):
    model = Model(width).to(device="cuda", memory_format=torch.channels_last_3d)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    return model


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    m = pd.read_csv(PREV / "manifest.csv")
    src = m[m.dataset.eq("rlvs_full") & m.split.isin(["train", "val"])]
    source_dir = PREV / "rlvs_full"
    assert src[["split","clip","index","label"]].to_dict("records") == json.loads(
        (source_dir / "training_membership.json").read_text())
    train, val = (src[src.split == s].reset_index(drop=True) for s in ("train", "val"))
    x, vx = frames(train, "rlvs_full"), frames(val, "rlvs_full")
    y, vy = torch.tensor(train.label.to_numpy()), torch.tensor(val.label.to_numpy())
    teacher = model_from(source_dir / f"teacher_{TEACHER_SEED}", 24)
    logits = torch.stack([predict(teacher,x), predict(teacher,x.flip([3]))], dim=1).cuda()
    mappings = []
    for mapping in MAPS:
        rng = np.random.default_rng(mapping)
        donor = np.arange(len(train))
        for label in (0, 1):
            ids = rng.permutation(np.flatnonzero(train.label == label))
            donor[ids] = np.roll(ids, 1)
        assert len(np.unique(donor)) == len(train) and (donor != np.arange(len(train))).all()
        assert np.array_equal(train.label.to_numpy(), train.label.to_numpy()[donor])
        mappings.append(train[["clip","label"]].assign(mapping=mapping, donor=train["clip"].to_numpy()[donor]))
        for seed in SEEDS:
            folder = OUT / str(mapping) / f"kd_{seed}"
            fit(folder,"kd",seed,x,y,vx,vy,logits[donor])
    pd.concat(mappings).to_csv(OUT/"donors.csv",index=False)
    old = pd.read_csv(PREV/"predictions.csv").query("source=='expanded'").assign(mapping=0)
    all_preds = [old]
    for dataset, split in [("owf","external_test"),("rlvs_full","new_test"),("hockey","test")]:
        part = m[(m.dataset==dataset)&(m.split==split)].reset_index(drop=True)
        images = frames(part,dataset)
        for mapping in MAPS:
            for seed in SEEDS:
                folder = OUT / str(mapping) / f"kd_{seed}"
                done = json.loads((folder/"done.json").read_text())
                pred = predict(model_from(folder,8),images)
                all_preds.append(prediction_rows(part,"expanded","shuffled",seed,"best",done["selected_epoch"],
                                                 pred).assign(mapping=mapping))
    pred = pd.concat(all_preds,ignore_index=True)
    results = []
    for target, target_rows in pred.groupby("target"):
        ref = target_rows[target_rows.method=="teacher"].set_index("clip")
        for (method,seed,mapping),g in target_rows.groupby(["method","seed","mapping"]):
            g = g.set_index("clip").loc[ref.index]
            assert g.index.is_unique and g.label.equals(ref.label)
            rho = [spearmanr(g.loc[g.label==k,"p_positive"],ref.loc[g.label==k,"p_positive"]).statistic
                   for k in (0,1)]
            results.append(dict(target=target,method=method,seed=seed,mapping=mapping,
                epoch=g.epoch.iloc[0],clips=len(g),auc=roc_auc_score(g.label,g.p_positive),
                rho=np.mean(rho),f1_pct=100*f1_score(g.label,g.prediction,average="macro"),
                recall1=g.loc[g.label==1,"prediction"].mean(),recall0=1-g.loc[g.label==0,"prediction"].mean()))
    scores = pd.DataFrame(results)
    metrics = ["auc","rho","f1_pct","recall1","recall0"]
    shuffled = scores.query("method=='shuffled'").set_index(["target","seed","mapping"])[metrics]
    paired = shuffled.reset_index()
    for method in ("kd","ls"):
        ref = scores[scores.method==method].set_index(["target","seed"])[metrics]
        joined = paired[["target","seed"]].join(ref,on=["target","seed"])
        for metric in metrics:
            paired[f"{method}_minus_shuffled_{metric}"] = joined[metric] - paired[metric]
    assert len(pred)==19*(563+199+157) and len(paired)==27
    for name,df in [("predictions",pred),("scores",scores),("paired",paired)]:
        df.to_csv(OUT/f"{name}.csv",index=False)
    print(scores.groupby(["target","method"])[metrics].mean().round(4).to_string())
    print(paired.query("target=='owf'")[["seed","mapping","kd_minus_shuffled_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
