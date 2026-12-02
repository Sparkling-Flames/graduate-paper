from pathlib import Path
import numpy as np
import pandas as pd
from compare import DISCOVERY, PAIRS, HERE

bouts = pd.read_csv(DISCOVERY/"stair_recovery"/"stair_bouts.csv").query("duration>=20").sort_values(["subject","start"])
sequence=bouts.groupby("subject").activity.apply(tuple)
bouts=bouts[bouts.subject.isin(sequence[sequence.map(lambda x: x==(12,13,12,13))].index)].copy()
bouts["repeat"]=bouts.groupby(["subject","activity"]).cumcount()+1
pred=pd.read_csv(PAIRS/"predictions.csv.gz")
rows=[]
for r in bouts.itertuples():
    s=pred[(pred.person==int(r.subject[-3:])) & (pred.activity==r.activity) &
           (pred.time>=r.start-.001) & (pred.time+3.99<=r.end+.001)]
    for span in [8,10,12]:
        phase=np.select([s.time+3.99<=r.start+span,s.time>=r.end-span,
                         (s.time>=r.start+span)&(s.time+3.99<=r.end-span)],
                        ["opening","ending","interior"],default="straddles_cut")
        for name,g in s.assign(phase=phase).groupby("phase"):
            for arm in ["ankle","fused"]:
                vote=g[arm]
                rows.append((r.subject,r.activity,r.repeat,span,name,arm,len(g),sum(vote==r.activity),
                             sum(vote==4),sum(vote==(25-r.activity))))
d=pd.DataFrame(rows,columns=["subject","activity","repeat","edge_seconds","phase","model","windows","correct",
                             "called_level_walk","called_opposite_stair"])
d.to_csv(HERE/"stair_phase_counts.csv",index=False)
m=d.query("model=='ankle' and edge_seconds==10").groupby(["activity","phase"])[["windows","correct","called_level_walk","called_opposite_stair"]].sum()
print(m)
print(d.query("model=='ankle' and activity==13").groupby(["edge_seconds","phase"])[["windows","correct"]].sum())
