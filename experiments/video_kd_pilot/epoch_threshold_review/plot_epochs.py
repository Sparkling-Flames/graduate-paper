"""Compare like-for-like recalibrated checkpoints on the four source validation folds."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root=Path(__file__).resolve().parent
parts=[]
for path in (root/"fits").glob("*/*/development.csv"):
    method,seed=path.parent.name.rsplit("_",1)
    parts.append(pd.read_csv(path).assign(method="Shuffle" if method.startswith("shuffle") else method.upper(),
                                          fold=int(path.parents[1].name),seed=int(seed)))
assert len(parts)==72
d=pd.concat(parts).groupby(["method","fold","seed","epoch"]).mean(numeric_only=True)
g=d.groupby(["method","epoch"]).mean()
g.to_csv(root/"development_by_epoch.csv")
fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
for metric,label,ax in zip(["val_f1","val_nll"],["Validation macro-F1 (%)","Validation NLL"],axes):
    for method in ("CE","LS","KD","Shuffle"):
        s=g.xs(method)[metric]
        ax.plot(s.index,s*(100 if metric=="val_f1" else 1),marker="o",label=method)
    ax.axvline(15,ls=":",lw=1,color="grey")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel(label)
    ax.grid(axis="y",alpha=.22)
axes[0].legend(frameon=False,ncol=2,fontsize=8)
fig.savefig(root/"validation_by_epoch.png",dpi=180)
