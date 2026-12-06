"""Paired OWF AUC interval conditional on these frozen students and exchange maps."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from evaluate import block_draws

p = pd.read_csv(out/"predictions.csv").query("target=='owf'")
rows = p[p.method=="teacher"].set_index("clip")
blocks, weights = block_draws(rows)
pos = rows.label.to_numpy()==1
nb = weights.shape[1]
pair_ids = nb*blocks[pos,None] + blocks[~pos][None,:]
den = (weights @ np.bincount(blocks[pos],minlength=nb))*(weights @ np.bincount(blocks[~pos],minlength=nb))
estimates = {}
for key,g in p[p.method.isin(["kd","shuffled","ls"])].groupby(["method","seed","mapping"]):
    s = g.set_index("clip").loc[rows.index,"p_positive"].to_numpy()
    diff = s[pos,None] - s[~pos][None,:]
    correct = (diff>0) + 0.5*(diff==0)
    counts = np.bincount(pair_ids.ravel(),weights=correct.ravel(),minlength=nb**2).reshape(nb,nb)
    point = correct.mean()
    np.testing.assert_allclose(point,roc_auc_score(pos,s))
    draws = np.einsum("ij,ij->i",weights @ counts,weights)/den
    estimates.setdefault(key[0],[]).append(np.r_[point,draws])
avg = {k:np.mean(v,axis=0) for k,v in estimates.items()}
result = []
for a,b in [("kd","shuffled"),("shuffled","ls"),("kd","ls")]:
    delta = avg[a]-avg[b]
    low,high = np.quantile(delta[1:],[.025,.975])
    result.append(dict(target="owf",comparison=f"{a}-{b}",delta_auc=delta[0],low95=low,high95=high))
df = pd.DataFrame(result)
df.to_csv(out/"owf_auc_intervals.csv",index=False)
print(df.to_string(index=False))
