"""Count paired development decisions and resample material groups with all seeds together."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
pairs = pd.read_csv(HERE / "paired_predictions.csv.gz")
summaries = []
for rule, part in pairs.groupby("rule"):
    assert part["clip"].nunique() == 924 and part.groupby("clip").seed.nunique().eq(3).all()
    for label, g in part.groupby("label"):
        totals = g.groupby("group")[["corrected","introduced"]].sum()
        sizes = g.groupby("group").size()
        w = np.random.default_rng(112).multinomial(len(sizes), np.full(len(sizes),1/len(sizes)),5000)
        delta = 100 * (w @ (totals.corrected - totals.introduced)) / (w @ sizes)
        lo, hi = np.quantile(delta, [.025,.975])
        summaries.append(dict(rule=rule,label=label,clips=g["clip"].nunique(),decisions=len(g),
            rich_errors=g.rich_p.gt(.5).ne(label).sum(), matched_errors=g.matched_p.gt(.5).ne(label).sum(),
            corrected=g.corrected.sum(),introduced=g.introduced.sum(), corrected_clips=g.loc[g.corrected,"clip"].nunique(),
            introduced_clips=g.loc[g.introduced,"clip"].nunique(), recall_delta_pp=100*(g.corrected.mean()-g.introduced.mean()),
            lo=lo,hi=hi))
scores=[]
for (rule,fold,seed),g in pairs.groupby(["rule","fold","seed"]):
    for model in ("rich","matched"):
        p=g[model+"_p"]
        scores.append(dict(rule=rule,fold=fold,seed=seed,model=model,
                           f1=100*f1_score(g.label,p>.5,average="macro"),auc=roc_auc_score(g.label,p)))
pd.DataFrame(summaries).to_csv(HERE/"counts.csv",index=False)
pd.DataFrame(scores).to_csv(HERE/"scores.csv",index=False)
nv=pairs.query("label==0").groupby(["rule","fold","group","clip"])[["corrected","introduced"]].sum()
nv[nv.sum(axis=1)>0].to_csv(HERE/"nonviolent_clips.csv")
print(pd.DataFrame(summaries).round(3).to_string(index=False))
print(pd.DataFrame(scores).groupby(["rule","model"])[["f1","auc"]].mean())
