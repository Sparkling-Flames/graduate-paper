"""Plot only the protocol's selected checkpoints; scores are read from the final evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    score = pd.read_csv(RESULTS / "test_summary.csv").query("checkpoint == 'best'")
    score = score.pivot(index=["source", "target"], columns="method", values="macro_f1_pct")
    ci = pd.read_csv(RESULTS / "paired_intervals.csv").query(
        "checkpoint == 'best' and comparison == 'kd_minus_ls'").set_index(["source", "target"])
    order = [("rlvs","rlvs"), ("hockey","hockey"), ("rlvs","hockey"), ("hockey","rlvs")]
    names = ["RLVS subset → RLVS subset", "Hockey → Hockey", "RLVS subset → Hockey", "Hockey → RLVS subset"]
    ci = ci.loc[order]
    score = score.loc[order]
    pos = np.arange(len(order))
    fig, (a,b) = plt.subplots(1,2,figsize=(11.6,4),gridspec_kw={"width_ratios":[1.4,1]})
    for m, delta, color, label in [("ce",-.22,"#677681","Hard labels"),
                                  ("ls",0,"#278278","Label smoothing"),("kd",.22,"#bc5940","Distillation")]:
        a.scatter(score[m], pos+delta, color=color, s=40, label=label)
    a.set(yticks=pos, yticklabels=names, xlabel="Test macro-F1 (%)", title="Fixed lightweight student")
    a.set_xlim(max(0,5*np.floor((score[["ce","ls","kd"]].min().min()-3)/5)),
               min(100,5*np.ceil((score[["ce","ls","kd"]].max().max()+3)/5)))
    for y,row in enumerate(ci.itertuples()):
        b.hlines(y,row.low95_pp,row.high95_pp,color="#425d70",lw=2)
        b.plot(row.mean_pp,y,"o",color="#425d70",ms=6)
    b.axvline(0,lw=1,color="#989fa2",ls="--")
    b.set(yticks=pos,yticklabels=[],xlabel="KD minus label smoothing (percentage points)",
          title="Paired difference and 95% interval")
    for ax in (a,b):
        ax.set_ylim(3.56,-.56)
        ax.axhline(1.5,color="#bbc4c6",lw=.8)
        ax.grid(axis="x",color="#dce2e4",alpha=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.03),ncol=3,frameon=False)
    fig.subplots_adjust(left=.22,right=.98,top=.87,bottom=.28,wspace=.18)
    fig.savefig(RESULTS/"video_kd.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
