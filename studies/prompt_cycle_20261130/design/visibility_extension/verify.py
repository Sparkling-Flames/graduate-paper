"""Native discrete phases, binary-background counterfactual, and isolated-event prediction."""
from pathlib import Path
from zipfile import ZipFile
from itertools import chain
from functools import lru_cache
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"experiment"))
from event_visibility import DATA,records,targets,counts,phase_hits

LABELS={"lying":1,"sitting":2,"standing":3,"walking":4,"transfers":5}

def mobi_files(audit):
    with ZipFile(DATA/"MobiG_labeled.zip") as z:
        for name in sorted(n for n in z.namelist() if n.startswith("data_with_label/") and n.endswith(".csv")):
            with z.open(name) as f:
                d=pd.read_csv(f,usecols=["ts_ms","posture"])
            t=d.ts_ms.to_numpy(float)
            assert np.isfinite(t).all() and set(d.posture.dropna())<=set(LABELS)
            y=d.posture.map(LABELS).fillna(0).to_numpy(int)
            user=int(name.split("/")[1][1:])
            rec=Path(name).stem
            # Match the published protocol's nominal 52 Hz; protect sample gaps.
            breaks=(np.diff(t)<=0)|(np.diff(t)>1500/52)
            starts=np.flatnonzero((y==5)&np.r_[True,y[:-1]!=5])
            ends=np.flatnonzero((y==5)&np.r_[y[1:]!=5,True])+1
            file_cuts=np.r_[0,np.flatnonzero(breaks)+1,len(y)]
            initial=len(starts)
            clipped=((starts==0)|(ends==len(y)))
            audit.append((user,rec,len(y),initial,int(clipped.sum()),int((starts==0).sum()),int((ends==len(y)).sum()),int(breaks.sum())))
            for j,(a,b) in enumerate(zip(file_cuts[:-1],file_cuts[1:])):
                yield "Mobi-G",user,f"{rec}#{j}",52,y[a:b],None

def continuous(r,same):
    if r<.5:
        return 0 if same else max(0,3*r-1)
    return min(1,r)

@lru_cache(None)
def discrete(d,w,left,c,right):
    # x is the number of preceding samples in the window that first intersects the event.
    # Subsequent windows hold only the event plus the right background (or are pure).
    if d>=2*w-1:
        return 1.
    wins=0
    for x in range(w):
        span=min(w-x,d)
        tail=w-x-span
        left_comp=x+(tail if right==left else 0)
        right_comp=0 if right==left else tail
        wins_first=(span>left_comp or (span==left_comp and c<left)) and (span>right_comp or (span==right_comp and c<right))
        extra=d-span
        wins_next=extra>0 and (extra>=w or extra>w-extra or (extra==w-extra and c<right))
        wins+=wins_first or wins_next
    return wins/w

def verify(audit):
    rows=[]
    for ds,u,rec,hz,y,_ in chain(records(),mobi_files(audit)):
        ids=targets(ds) if ds!="Mobi-G" else [5]
        cuts=np.r_[0,np.flatnonzero(np.diff(y))+1,len(y)]
        candidates=[i for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])) if 0<a<b<len(y) and y[a] in ids]
        if not candidates:
            continue
        for sec in (1,1.5,3):
            w=round(sec*hz)
            if len(y)<w:
                continue
            h=counts(y,w)
            for i in candidates:
                a,b=cuts[i:i+2]
                c=int(y[a]); left=int(y[a-1]);right=int(y[b])
                starts=np.arange(max(0,a-w+1),min(len(y)-w,b-1)+1)
                z=h[starts]
                rates=[phase_hits(starts[mask],w) for mask in [
                      z.argmax(1)==c,z[:,c]==z.max(1),z[:,1:].argmax(1)+1==c,
                      2*z[:,c]>w,2*z[:,c]>=w]]
                qualified=a-cuts[i-1]>=w-1 and cuts[i+2]-b>=w-1
                predicted=discrete(int(b-a),w,left,c,right)
                r=(b-a)/w
                ideal=continuous(r,left==right) if r!=.5 else np.nan
                rows.append((ds,u,rec,c,a,b,sec,(b-a)/hz,left,right,a>=w and len(y)-b>=w,qualified,
                             *rates,predicted,ideal,r))
    cols=["dataset","person","record","class","start","end","seconds","duration","left","right","interior","qualified",
          "coverage","favour_ties","ignore_unknown","binary_strict","binary_tie","discrete_prediction","continuous_prediction","d_by_w"]
    return pd.DataFrame(rows,columns=cols)

if __name__=="__main__":
    audit=[]
    out=verify(audit)
    eligible=out[out.qualified]
    assert np.allclose(eligible.coverage,eligible.discrete_prediction)
    previous=pd.read_csv(HERE.parents[1]/"experiment"/"event_visibility.csv.gz")
    keys=["dataset","person","record","start","seconds"]
    old=previous.rename(columns={"window_s":"seconds"})
    joined=old.merge(out,on=keys,validate="one_to_one")
    assert len(joined)==len(old) and np.allclose(joined.coverage_x,joined.coverage_y)
    files=pd.DataFrame(audit,columns=["person","file","samples","raw_events","file_edge_events","start_edge","end_edge","gap_breaks"])
    files.to_csv(HERE/"mobi_files.csv",index=False)
    out.to_csv(HERE/"visibility.csv.gz",index=False)
    summ=out.groupby(["dataset","seconds"]).agg(events=("coverage","size"),persons=("person","nunique"),
                  phase_mean=("coverage","mean"),never=("coverage",lambda s:(s==0).sum()),binary=("binary_strict","mean"),
                  binary_never=("binary_strict",lambda s:(s==0).sum()),qualified=("qualified","sum"),tie=("favour_ties","mean"))
    summ.to_csv(HERE/"summary.csv")
    print(summ)
    print("Mobi-G file counts",files.iloc[:,2:].sum().to_dict(),"files",len(files),"users",files.person.nunique())
