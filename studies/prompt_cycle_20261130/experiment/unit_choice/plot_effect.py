"""Show paired classifier outcomes on the original HAPT scale and two independent sources."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
native = pd.read_csv(CYCLE / "design/unit_transfer/scores.csv").query("source_split == 'test'").set_index("model")
external = pd.read_csv(CYCLE / "argument/unit_external/scores.csv").query("person == 'all' and truth == 'all'")
names = ["ResNet-SE5", "CNN-PFF", "IMUTransformer", "RNN", "TS2Vec", "TS-TCC"]
keys = ["diet_resnetse5_uci","tfc_cnnpff_uci","tfc_imutransformer_uci","tfc_rnn_uci","tfc_ts2vec_uci","tfc_tstcc_uci"]
assert set(keys) == set(native.index)
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), sharey=True)
groups = [("HAPT", "6 people · 806 windows"), ("RealWorld_waist", "3 people · 2,160 windows"), ("MotionSense", "5 people · 885 windows")]
for ax, (domain, subtitle) in zip(axes, groups):
    if domain == "HAPT":
        low, si = (native.loc[keys, c].to_numpy()*100 for c in ["accuracy_g","accuracy_si"])
    else:
        group = external[external.domain == domain].set_index("model").loc[keys]
        low, si = (group[c].to_numpy()*100/group.n.to_numpy() for c in ["small_correct","si_correct"])
    y = np.arange(len(keys))
    ax.hlines(y, np.minimum(low,si), np.maximum(low,si), color="#a0b1bc", linewidth=2)
    ax.scatter(low,y,color="#b45426",s=40,label="Acceleration in g",zorder=3)
    ax.scatter(si,y,color="#146767",s=40,label="Acceleration in m/s²",zorder=4)
    ax.set(xlim=(0,101),xticks=[0,25,50,75,100],xlabel="Accuracy (%)")
    ax.grid(axis="x",alpha=.16)
    ax.set_title(f"{domain.replace('_',' ')}\n{subtitle}",fontsize=10)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].set_yticks(np.arange(len(keys)),names)
axes[0].set_ylim(5.5,-.5)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="lower center",frameon=False)
fig.subplots_adjust(left=.145,right=.99,top=.84,bottom=.24,wspace=.12)
fig.savefig(HERE/"paired_accuracy.png",dpi=180,bbox_inches="tight",facecolor="white")
