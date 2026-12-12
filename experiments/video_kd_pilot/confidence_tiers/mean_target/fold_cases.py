"""Trace exact-minus-mean AUC to paired seeds, named clips and material-group pairs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import SEEDS
from analyze_transfer import pair_credit


def main():
    out = HERE / "fold_cases"
    out.mkdir(exist_ok=True)
    src = pd.read_csv(HERE.parent / "predictions.csv.gz").query("source == 'rlvs_dev' and method in ['kd', 'ce']")
    meta = src[["clip", "fold", "group", "label", "teacher_p"]].drop_duplicates()
    assert len(meta) == meta["clip"].nunique() == 924
    data = pd.concat([src, pd.read_csv(HERE / "predictions.csv.gz")], ignore_index=True)
    keys = ["fold", "clip", "group", "label"]
    p = data.pivot(index=[*keys, "seed"], columns="method", values="p").reset_index().merge(
        meta, on=keys, validate="many_to_one")
    assert len(p) == 2772 and p.notna().all().all() and set(p.seed) == set(SEEDS)
    runs, clips, pairs = [], [], []
    for (fold, seed), rows in p.groupby(["fold", "seed"]):
        v, nv = [rows.loc[rows.label.eq(y)].sort_values("clip").copy() for y in (1, 0)]
        wins = {m: pair_credit(v[m].to_numpy(), nv[m].to_numpy()) for m in ("kd", "mean", "ce", "teacher_p")}
        d = wins["kd"] - wins["mean"]
        good, bad = np.maximum(d, 0), np.maximum(-d, 0)
        ce_errors = 1 - wins["ce"]
        auc = {m+"_auc": w.mean() for m,w in wins.items()}
        for m in wins:
            np.testing.assert_allclose(auc[m+"_auc"], roc_auc_score(rows.label, rows[m]), atol=1e-12)
        runs.append(dict(fold=fold, seed=seed, violent=len(v), nonviolent=len(nv), pairs=d.size,
                         **auc, auc_gain=d.mean(), gained_credit=good.sum(), lost_credit=bad.sum(),
                         rescued_fraction=good.sum()/(1-wins["mean"]).sum(),
                         lost_fraction=bad.sum()/wins["mean"].sum(),
                         delta_ce_wrong=(d*ce_errors).sum()/ce_errors.sum(),
                         delta_ce_right=(d*(1-ce_errors)).sum()/(1-ce_errors).sum()))
        for frame, axis in [(v, 1), (nv, 0)]:
            clips.append(frame.assign(opponents=d.shape[axis], mean_correct_order=wins["mean"].sum(axis=axis),
                                      kd_correct_order=wins["kd"].sum(axis=axis), gained=good.sum(axis=axis),
                                      lost=bad.sum(axis=axis), net=d.sum(axis=axis), rate_delta=d.mean(axis=axis)))
        pairs.append(pd.DataFrame(dict(fold=fold, seed=seed, v_clip=np.repeat(v["clip"], len(nv)).to_numpy(),
                                       nv_clip=np.tile(nv["clip"], len(v)), v_group=np.repeat(v.group, len(nv)).to_numpy(),
                                       nv_group=np.tile(nv.group, len(v)), mean_order=wins["mean"].ravel(),
                                       kd_order=wins["kd"].ravel(), net=d.ravel())))
    runs = pd.DataFrame(runs)
    # Give the same weight to each fold and seed when defining the common CE-error mix.
    wrong_share = 1-runs.ce_auc.mean()
    runs["standardized_gain"] = wrong_share*runs.delta_ce_wrong + (1-wrong_share)*runs.delta_ce_right
    runs["common_ce_wrong_fraction"] = wrong_share
    np.testing.assert_allclose(runs.auc_gain, (1-runs.ce_auc)*runs.delta_ce_wrong + runs.ce_auc*runs.delta_ce_right)
    archived = pd.read_csv(HERE / "fold_seed_differences.csv").query("current=='kd' and reference=='mean'")
    np.testing.assert_allclose(runs.auc_gain, archived.set_index(["fold","seed"]).loc[
        pd.MultiIndex.from_frame(runs[["fold","seed"]]), "auc"], atol=1e-12)
    runs.to_csv(out / "seed_results.csv", index=False)
    clips = pd.concat(clips)
    clips.to_csv(out / "clip_seed.csv.gz", index=False)
    group_seeds = clips.groupby(["fold", "label", "group", "seed"]).agg(
        clips=("clip","size"), opponents_per_clip=("opponents","first"),
        gained=("gained","sum"), lost=("lost","sum"), net=("net","sum"))
    group_seeds.to_csv(out / "group_seed.csv")
    by_clip = clips.groupby(keys).agg(opponents=("opponents","first"), avg_gain=("gained","mean"),
                  avg_loss=("lost","mean"), avg_net=("net","mean"), avg_rate=("rate_delta","mean"),
                  positive_seeds=("net",lambda s: (s>0).sum()), negative_seeds=("net",lambda s: (s<0).sum()))
    by_clip.to_csv(out / "clips.csv")
    pairs = pd.concat(pairs, ignore_index=True)
    index = ["fold", "v_group", "nv_group", "v_clip", "nv_clip"]
    per_pair = pairs.pivot(index=index, columns="seed", values="net")
    assert per_pair.notna().all().all() and len(per_pair)==48840
    per_pair.to_csv(out / "pair_seed_changes.csv.gz")
    cell = pairs.groupby(["fold","v_group","nv_group","seed"]).net.agg(["size","mean","sum"]).reset_index()
    cells = cell.groupby(["fold","v_group","nv_group"]).agg(pairs=("size","first"), avg_net=("sum","mean"),
                   avg_rate=("mean","mean"), positive_seeds=("sum",lambda s:(s>0).sum()),
                   negative_seeds=("sum",lambda s:(s<0).sum()))
    cells.to_csv(out / "group_pairs.csv")
    for label in (0, 1):
        total = clips[clips.label.eq(label)].groupby(["fold", "seed"]).net.sum()
        target = runs.set_index(["fold", "seed"]).eval("pairs * auc_gain")
        np.testing.assert_allclose(total, target.loc[total.index], atol=1e-10)
    print(runs.groupby("fold")[["ce_auc","teacher_p_auc","mean_auc","kd_auc","gained_credit","lost_credit",
              "rescued_fraction","lost_fraction","delta_ce_wrong","delta_ce_right","standardized_gain"]].mean().round(4).to_string())
    print(by_clip.reset_index().groupby(["fold","label"]).positive_seeds.value_counts().unstack(fill_value=0))
    print(cells.reset_index().groupby("fold").avg_net.agg(["size",lambda s:(s>0).sum()]))
    print("Three-seed pair gains and losses")
    print(pd.concat([(per_pair>0).all(axis=1).groupby(level=0).sum(),(per_pair<0).all(axis=1).groupby(level=0).sum()],axis=1))


if __name__ == "__main__":
    main()
