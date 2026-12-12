from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    data=pd.read_csv(HERE/"source_windows_v2.csv.gz")
    scores=pd.read_csv(HERE/"auxiliary_folds.csv")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.4,3.2),layout="constrained")
    for ds,color,shift in [("MotionSense","#177873",-.10),("UCI","#94501b",.10)]:
        g=np.sort(data.loc[data.dataset==ds,"offset_sec"].abs())
        ax.step(g,np.arange(1,len(g)+1)*100/len(g),where="post",color=color,label=ds)
        p=scores[scores.dataset==ds].pivot(index="user",columns="training_targets",values="mean_absolute_error_log10_g")
        order=["released","aligned"]
        for _,row in p.iterrows():
            bx.plot(np.array([0,1])+shift,row[order],color=color,lw=.9,alpha=.52)
        bx.plot(np.array([0,1])+shift,p[order].mean(),marker="o",color=color,label=ds,lw=2.5)
    ax.set(xlabel="Absolute start offset (s)",ylabel="Cumulative share of windows (%)",xlim=(0,190),ylim=(0,103),title="Source location across all windows")
    bx.set(xticks=[0,1],xticklabels=["Published index","Reconstructed interval"],ylabel="MAE (log10 g)",xlim=(-.4,1.4),title="Held-out participants")
    for a in [ax,bx]:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.2)
        a.legend(frameon=False,fontsize=8)
    fig.savefig(HERE/"source_alignment.png",dpi=180)
