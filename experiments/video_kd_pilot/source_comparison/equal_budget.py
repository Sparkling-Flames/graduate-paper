"""Match train/val class counts to OWF, with unchanged common test clips.

Fixed before reading matrix scores. Random sample within the original source
training and validation strata (seed 1121205); one draw and one teacher per source.
"""
import os
import numpy as np
import pandas as pd
import torch

from run import OUT, train, train_shuffled, collect, score

if __name__=="__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    work = OUT/"equal_budget"
    work.mkdir(exist_ok=True)
    m = pd.read_csv(OUT/"manifest.csv")
    owf = m[m.dataset.eq("owf") & m.split.isin(["train","val"])]
    counts = owf.groupby(["split","label"]).size()
    rng = np.random.default_rng(1121205)
    sources = ["rlvs_full","hockey"]
    for source in sources:
        for (split,label),n in counts.items():
            pool = m.index[m.dataset.eq(source)&m.split.eq(split)&m.label.eq(label)]
            keep = rng.choice(pool,n,replace=False)
            m.loc[pool.difference(keep),"split"] = "unused_equal_budget"
    sizes = m[m.split.isin(["train","val"])].groupby(["split","label","dataset"]).size().unstack()
    assert sizes.nunique(axis=1).eq(1).all()
    m.to_csv(work/"manifest.csv",index=False)
    for source in sources:
        train(source,work=work)
        train_shuffled(source,m,work/source,work)
    prior = pd.read_csv(OUT/"predictions.csv").query("source=='owf'")
    p = collect(m,prior,[(s,work/s) for s in sources],work)
    p.to_csv(work/"predictions.csv",index=False)
    scores, comparisons, pairs = score(p)
    for name, df in [("scores",scores),("comparisons",comparisons),("paired",pairs)]:
        df.to_csv(work/f"{name}.csv",index=False)
    print(comparisons.query("baseline=='shuffled'").round(4).to_string(index=False))
