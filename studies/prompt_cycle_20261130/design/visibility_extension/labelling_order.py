"""Check how grouping transition subtypes differs from collapsing all backgrounds."""
from verify import HERE,records,targets,counts,phase_hits
import numpy as np
import pandas as pd

rows=[]
for ds,u,rec,hz,y,_ in records():
    ids=targets(ds)
    w=3*hz
    if len(y)<w:
        continue
    bounds=np.r_[0,np.flatnonzero(np.diff(y))+1,len(y)]
    starts_stops=[(a,b) for a,b in zip(bounds[:-1],bounds[1:]) if a>0 and b<len(y) and y[a] in ids]
    if not starts_stops:
        continue
    hist=counts(y,w)
    tot=sum(hist[:,k] for k in ids if k<hist.shape[1])
    post=np.isin(hist.argmax(1),ids)
    condensed=hist.copy()
    for k in ids:
        if k<condensed.shape[1]:
            condensed[:,k]=0
    condensed[:,min(ids)]=tot
    pre=condensed.argmax(1)==min(ids)
    for a,b in starts_stops:
        j=np.arange(max(0,a-w+1),min(len(y)-w,b-1)+1)
        rates=[phase_hits(j[mask[j]],w) for mask in (post,pre,2*tot>w,2*tot>=w)]
        rows.append((ds,u,rec,a,b,*rates))
d=pd.DataFrame(rows,columns=["dataset","person","record","start","end","group_after_vote","group_subtypes_first","collapse_both_strict","collapse_both_favor"])
d.to_csv(HERE/"label_order.csv.gz",index=False)
for ds,g in d.groupby("dataset"):
    print(ds,g.iloc[:,5:].mean().to_dict(),(g.iloc[:,5:]==0).sum().to_dict())
