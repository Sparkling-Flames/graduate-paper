"""Summarize within-event contrasts. Each participant is one bootstrap cluster."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
events = pd.read_csv(OUT/"clock_events.csv.gz")
index = ["dataset","model","person","event"]
wide = events.pivot_table(index=index,columns="rule",values="hit",aggfunc="mean")
a_max = events.query("rule == 'A'").groupby(index).hit.max()
assert np.array_equal(a_max,wide.B)
assert (wide.C <= wide.B).all() and (wide.C <= wide.D).all()
wide = wide.assign(phase_gain=wide.B-wide.A,interior_veto=wide.B-wide.C,
                   shorter_run=wide.D-wide.C,matched_gain=wide.C-wide.A,
                   total_gain=wide.D-wide.A)
assert np.allclose(wide.total_gain,wide.phase_gain-wide.interior_veto+wide.shorter_run)
people = wide.groupby(level=index[:3]).mean()
people["n"] = wide.groupby(level=index[:3]).size()
people.to_csv(OUT/"clock_by_person.csv")
summary = wide.groupby(level=index[:2]).mean()
summary["n"] = wide.groupby(level=index[:2]).size()
summary.to_csv(OUT/"clock_summary.csv")
intervals = []
rng = np.random.default_rng(117)
for (data,model),g in people.groupby(level=index[:2]):
    for col in ("total_gain","matched_gain","phase_gain","interior_veto","shorter_run"):
        v = g[col].to_numpy()
        sample = rng.choice(v,(10000,len(v))).mean(1)
        intervals.append(dict(dataset=data,model=model,contrast=col,n_people=len(v),
                         person_mean=v.mean(),minimum=v.min(),maximum=v.max(),
                         positive=(v>1e-9).sum(),negative=(v < -1e-9).sum(),
                         p025=np.quantile(sample,.025) if len(v)>=8 else np.nan,
                         p975=np.quantile(sample,.975) if len(v)>=8 else np.nan))
pd.DataFrame(intervals).to_csv(OUT/"participant_sensitivity.csv",index=False)

alarms = pd.read_csv(OUT/"clock_burden.csv")
agg = alarms.groupby(["dataset","model","rule"])[["known_hours","wrong_starts",
                                                 "wrong_points","known_points"]].sum()
agg["wrong_starts_per_hour"] = agg.wrong_starts / agg.known_hours
agg["wrong_confirmed_fraction"] = agg.wrong_points / agg.known_points
agg.to_csv(OUT/"clock_burden_summary.csv")
print(summary.round(4).to_string())
print(agg[["wrong_starts_per_hour","wrong_confirmed_fraction"]].round(3).to_string())

fig,axes = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
order = [("OPPORTUNITY","ce_end"),("OPPORTUNITY","kd_mode"),("HAPT","forest"),("Daphnet","forest")]
names = ["OPP · direct","OPP · distilled","HAPT","Daphnet"]
colors = ["#254D70","#B45D2F","#008575","#774A84"]
for key,name,color in zip(order,names,colors):
    axes[0].plot(range(4),100*summary.loc[key,["A","B","C","D"]].values,
                 marker="o",color=color,label=name)
axes[0].set(xticks=range(4),xticklabels=["A · coarse","B · shifted","C · all 11","D · last 3"],
            ylabel="Confirmed events (%)",title="Same classifier, four confirmation rules")
axes[0].legend(fontsize=8,frameon=False,ncol=2)
split = pd.read_csv(OUT/"summary.csv").query("stride==5").set_index(["dataset","model"]).loc[order]
base = np.zeros(4)
for col,label,color in [("clock","Too few updates","#8296A8"),("votes","Too few correct","#254D70"),
                       ("interrupted","Interrupted votes","#C8763F")]:
    vals=100*split[col].to_numpy()
    axes[1].barh(names,vals,left=base,label=label,color=color)
    base+=vals
axes[1].invert_yaxis()
axes[1].set(xlabel="Share of all events (%)",title="Source of misses at the coarse rate")
axes[1].legend(fontsize=8,frameon=False,loc="upper right")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(OUT/"confirmation.png",dpi=190)
