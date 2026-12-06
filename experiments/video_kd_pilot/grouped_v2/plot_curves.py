"""Development learning curves; each fold and initialization has equal weight."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out=Path(__file__).resolve().parent
original=pd.read_csv(out/"development_curves.csv").query("variant=='ce'")
variants=pd.read_csv(out/"stopping_folds.csv")
settings=json.loads((out/"stop_rule.json").read_text())
fig,axes=plt.subplots(2,2,figsize=(10,6.7),sharex=True,layout="constrained")
for col,(source,label) in enumerate([("rlvs_full","RLVS"),("owf","OWF")]):
    choice=settings[source]
    base=original[original.source.eq(source)].groupby("epoch").mean(numeric_only=True)
    fixed=variants[variants.source.eq(source)&variants.variant.eq(choice["variant"])].groupby("epoch").mean(numeric_only=True)
    axes[0,col].set_title(f"{label}   |   selected epoch {choice['epoch']}",loc="left",fontweight="bold")
    for row,(metric,caption) in enumerate([("nll","True-label NLL"),("f1","Macro-F1 (%)")]):
        ax=axes[row,col]
        scale=100 if metric=="f1" else 1
        for part,color in [("train","#77828a"),("val","#1e4970")]:
            ax.plot(base.index,base[f"{part}_{metric}"]*scale,color=color,lw=1.6,label=f"Original {part}")
        ax.plot(fixed.index,fixed[f"val_{metric}"]*scale,"o-",color="#bf552d",label="Corrected validation")
        ax.axvline(choice["epoch"],ls="--",lw=1,color="#a35a3b")
        ax.set_ylabel(caption)
        ax.grid(axis="y",alpha=.2)
        if row==1: ax.set_xlabel("Training epoch")
axes[0,0].legend(frameon=False,fontsize=8)
fig.savefig(out/"learning_curves.png",dpi=175)
