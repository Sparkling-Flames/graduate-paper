"""Post hoc checks using explicit notifications, refractory time and fixed score thresholds."""
from itertools import chain
import pandas as pd
from run import OUT, opportunity, hapt, daphnet, clock_controls, torch

torch.set_num_threads(2)
notifications, alternatives = [], []
for stream in chain(opportunity(), hapt(), daphnet(alternative_thresholds=True)):
    clock_events, _ = clock_controls(stream,notifications)
    if stream[0]=="Daphnet":
        alternatives.extend(clock_events)
out = pd.DataFrame(notifications)
out.to_csv(OUT/"notification_records.csv",index=False)
g = out.groupby(["dataset","model","rule","hold_ms"])[["events","detected","false_starts","known_hours"]].sum()
g["notification_recall"] = g.detected / g.events
g["wrong_starts_per_hour"] = g.false_starts / g.known_hours
g.to_csv(OUT/"notification_summary.csv")
alt = pd.DataFrame(alternatives).groupby(["model","rule"]).hit.mean().unstack()
alt.to_csv(OUT/"threshold_sensitivity.csv")
print(alt.round(4).to_string())
