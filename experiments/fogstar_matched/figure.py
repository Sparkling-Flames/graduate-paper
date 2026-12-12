"""Plot event counts at measured equal false-alarm counts, including alternative clock phases."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

root=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,2,figsize=(9.5,3.45),layout="constrained")
for ax,folder,title in zip(axes,["results","turning_results"],["FoG-STAR · 26 episodes","Turning in place · 107 episodes"]):
    path=root/folder
    data=pd.read_csv(path/"summary.csv").query("target=='fog' and mode=='matched'")
    for rule,color,marker in [("A","#264c69","o"),("D","#bc592c","s")]:
        d=data[data.rule==rule]
        ax.plot(d.fph,d.hits,label=f"{rule} · "+("slow" if rule=="A" else "fast"),color=color,marker=marker)
    phase=pd.read_csv(path/"coarse_phase_check.csv").query("target=='fog'")
    x=data.query("budget==12").fph.iloc[0]
    ax.scatter([x]*len(phase),phase.hits,s=58,facecolors="none",edgecolors="#438677",
               linewidths=1.5,label="A · 5 matched phases",zorder=3)
    ax.set(title=title,xlabel="False notifications per monitored hour",ylabel="Episodes detected")
    ax.set_xticks([6,12,18,24])
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
axes[0].legend(loc="best",frameon=False,fontsize=8)
fig.savefig(root/"matched_events.png",dpi=175)
