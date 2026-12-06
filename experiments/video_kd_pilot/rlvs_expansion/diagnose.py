"""Post-hoc ranking and class recall on saved predictions, without threshold fitting."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

out = Path(__file__).resolve().parent
p = pd.read_csv(out / "predictions.csv")
rows = []
for (source, target, method, seed), group in p.groupby(["source", "target", "method", "seed"]):
    positive = group.label.eq(1)
    rows.append(dict(cohort=source, target=target, method=method, seed=seed,
                     auc=roc_auc_score(group.label, group.p_positive),
                     recall_positive=group.loc[positive, "prediction"].mean(),
                     recall_negative=1-group.loc[~positive, "prediction"].mean()))
pd.DataFrame(rows).to_csv(out / "ranking_and_recall.csv", index=False)
