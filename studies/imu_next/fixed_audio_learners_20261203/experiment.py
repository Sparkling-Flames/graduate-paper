"""Hold the training table fixed and change the learner in the test-audio substitution."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import inputs, bootstrap_curve, SOURCES, UNITS
from learner_context_20261202.run import predict, standardized

SEEDS = {"extra8": range(1, 2), "extra128": range(1, 21), "rbf": [0], "rbf_by_platform": [0]}


def run(cache):
    meta, acc, audio, lat, test, plans = inputs(cache)
    y, labels = pd.factorize(meta.label, sort=True)
    _, person = np.unique(meta.person.iloc[test], return_inverse=True)
    platform = meta.platform.to_numpy()
    slots = meta.iloc[test].groupby("record").win
    anchor = (3 - slots.transform("sum")).to_numpy()
    old = np.load(HERE.parent / "fixed_train_audio_20261202/predictions.npz")
    assert np.array_equal(old["truth"], y[test]) and np.array_equal(old["person"], person)
    predictions = {m: np.full((2,3,len(seeds),2,3,len(test)), -1, np.int8) for m,seeds in SEEDS.items()}
    for r in range(3):
        for train, seen in plans:
            train_block = audio[train, (meta.win.to_numpy()[train] + r) % 3]
            train_keys = {tuple(row) for row in train_block}
            blocks = [audio[test, (anchor + r + j) % 3] for j in range(3)]
            for j, block in enumerate(blocks):
                np.testing.assert_array_equal([tuple(row) in train_keys for row in block], seen & (j == 0))
            rows = np.r_[train, np.tile(test, 3)]
            tr, te = np.arange(len(train)), np.arange(len(train), len(rows))
            all_audio = np.vstack([train_block, *blocks])
            for u, unit in enumerate(UNITS):
                x = np.column_stack([acc[unit][rows], all_audio, lat[rows]])
                for model, seeds in SEEDS.items():
                    values = standardized(x, tr, platform[rows], model == "rbf_by_platform") if model.startswith("rbf") else x
                    outputs = Parallel(n_jobs=4, prefer="threads")(
                        delayed(predict)(model, seed, values, tr, te, y[rows]) for seed in seeds)
                    for k, out in enumerate(outputs):
                        for side, mask in enumerate((seen, ~seen)):
                            predictions[model][u,r,k,side][:,mask] = out.reshape(3,-1)[:,mask]
        print("finished rotation", r, flush=True)
    for arr in predictions.values():
        assert arr.min() >= 0
    np.testing.assert_array_equal(predictions["extra8"], old["predictions"][:,:,:1])
    predictions["extra8"] = old["predictions"]
    people, _ = pd.factorize(meta.person.iloc[test], sort=True)
    assert np.array_equal(people, person)
    n = len(np.unique(person))
    weights = np.random.default_rng(2718).multinomial(n, np.full(n,1/n), size=2000)
    pd.DataFrame({"window":np.arange(len(test)), "record":pd.factorize(meta.record.iloc[test])[0],
                  "pair":pd.factorize(pd.MultiIndex.from_frame(meta.iloc[test][["person","label"]]))[0],
                  "person":person,"slot":meta.win.iloc[test].to_numpy(),"platform":platform[test],
                  "class_id":y[test],"label":labels.take(y[test])}).to_csv(HERE/"test_index.csv",index=False)
    results, contrasts, stratified = [], [], []
    for model, pred in predictions.items():
        np.savez_compressed(HERE/(model+".npz"), predictions=pred, truth=y[test],person=person)
        curves = np.zeros((2,2,3,len(weights)))
        values = np.zeros((2,2,3))
        for u,r,k,side,j in np.ndindex(pred.shape[:-1]):
            p = pred[u,r,k,side,j]
            fraction = 1/(3*pred.shape[2])
            score = f1_score(y[test],p,average="macro",labels=np.arange(len(labels)),zero_division=0)*100
            values[u,side,j] += score*fraction
            curves[u,side,j] += 100*fraction*bootstrap_curve(y[test],p,person,weights,len(labels))
            seed = 0 if model.startswith("rbf") else k+1
            results.append((model,UNITS[u],r,seed,SOURCES[side],j,score))
            for group in np.unique(platform[test]):
                keep = platform[test]==group
                sub = f1_score(y[test][keep],p[keep],labels=np.arange(len(labels)),average="macro",zero_division=0)
                stratified.append((model,group,UNITS[u],SOURCES[side],j,100*sub))
        for name, selection in [("same",(1,0)),("other",(0,1)),("interaction",(1,-1))]:
            def effect(scores):
                g = scores[1] - scores[0]
                d = g[:,0] - g[:,1:].mean(axis=1)
                return selection[0]*d[0]+selection[1]*d[1]
            contrasts.append((model,name,effect(values),*np.percentile(effect(curves),[2.5,97.5])))
    df=pd.DataFrame(results,columns=["model","unit","rotation","seed","source","offset","f1_pct"])
    df.to_csv(HERE/"scores.csv",index=False)
    cells=df.groupby(["model","source","offset","unit"]).f1_pct.mean().unstack()
    cells["gain_pp"]=cells.common_g-cells.native
    cells.to_csv(HERE/"cells.csv")
    pd.DataFrame(contrasts,columns=["model","source","effect_pp","low_pp","high_pp"]).to_csv(HERE/"contrasts.csv",index=False)
    pd.DataFrame(stratified,columns=["model","platform","unit","source","offset","f1_pct"]).groupby(
        ["model","platform","source","offset","unit"]).f1_pct.mean().unstack().to_csv(HERE/"by_platform.csv")
    print(cells.round(3).to_string(),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))

