from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier


HERE = Path(__file__).resolve().parent
# One-based indices in the data dictionary: lower arm IMU and object accelerometers.
OBJECTS = {516: ('door1',208),517: ('door2',214),520: ('fridge',229),
           505: ('dishwasher',217),519: ('topdrawer',220),511: ('middledrawer',226),
           508: ('lowerdrawer',223)}
ARMS = [*range(64,70),*range(90,96)]


def phase_bins(x, t):
    if len(t)<8 or np.any(np.diff(t)<=0) or np.any(np.isfinite(x).mean(axis=0)<.8): return None
    target = np.linspace(t[0],t[-1],64)
    result = np.column_stack([np.interp(target,t[np.isfinite(col)],col[np.isfinite(col)]) for col in x.T])
    return result.reshape(16,4,-1).mean(1)


def extract(path):
    cases, coverage = [], []
    with ZipFile(path) as z:
        for n in sorted(i for i in z.namelist() if '-ADL' in i and i.endswith('.dat')):
            run = Path(n).stem
            cols=[1,250,*ARMS,*range(208,232)]
            raw = np.loadtxt(z.open(n),usecols=np.array(cols)-1)
            t,labels = raw[:,0],raw[:,1].astype(int)
            cuts = np.r_[0,np.flatnonzero(np.diff(labels))+1,len(labels)]
            for code,(obj,start) in OBJECTS.items():
                events=[(a,b,labels[a]//1000==404) for a,b in zip(cuts[:-1],cuts[1:]) if labels[a] in (406000+code,404000+code)]
                pairs=0
                for opening,closing in zip(events,events[1:]):
                    if opening[2] or not closing[2]:continue
                    pair=[]
                    for a,b,label in [opening,closing]:
                        channels=list(range(2,2+len(ARMS)))+[cols.index(c) for c in range(start,start+3)]
                        signal = phase_bins(raw[a:b,channels], t[a:b])
                        if signal is not None:pair.append((run[0:2],run,obj,int(label),signal))
                    if len(pair)==2:
                        cases.extend(pair)
                        pairs+=1
                coverage.append((run,obj,len(events),sum(not a[2] and b[2] for a,b in zip(events,events[1:])),pairs))
    pd.DataFrame(coverage,columns=['run','object','labelled_events','candidate_pairs','eligible_pairs']).to_csv(HERE/'coverage.csv',index=False)
    return cases


def data(x,mode):
    if mode=='change':
        return x[:,-4:].mean(1)-x[:,:4].mean(1)
    return x.reshape(len(x),-1)


def run(path):
    cases=extract(path)
    p,record,obj,y,x=map(np.array,zip(*cases))
    result=[]
    for o in np.unique(obj):
        for person in np.unique(p):
            tr=(obj==o)&(p!=person)
            te=(obj==o)&(p==person)
            if not te.any(): continue
            for sensor,cols in [('arms',slice(0,12)),('object',slice(12,15))]:
                s=x[:,:,cols]
                sign = np.array([1,1,1,-1,-1,-1]*2) if sensor=='arms' else np.ones(3)
                for treatment in ['real','real_half','open_physical','close_physical','open_plain','close_plain','open_sign_only','close_sign_only']:
                    if sensor=='object' and ('plain' in treatment or 'sign_only' in treatment):continue
                    if treatment=='real_half':
                        # Balance directions with one genuine label per training pair.
                        ids=np.flatnonzero(tr).reshape(-1,2)
                        subset=ids[np.arange(len(ids)),np.arange(len(ids)) % 2]
                        train,labels=s[subset],y[subset]
                    elif treatment=='real':
                        train,labels=s[tr],y[tr]
                    else:
                        ref=int(treatment.startswith('close'))
                        base=s[tr&(y==ref)]
                        if 'sign_only' in treatment:
                            reversed=base*sign
                        else:
                            reversed=base[:,::-1,:]*(sign if 'physical' in treatment else 1.)
                        train=np.concatenate([base,reversed])
                        labels=np.repeat([ref,1-ref],len(base))
                    for mode in ['all','change']:
                        model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
                        pred=model.fit(data(train,mode),labels).predict(data(s[te],mode))
                        for r in np.unique(record[te]):
                            idx=record[te]==r
                            for true in (0,1):
                                ix=idx&(y[te]==true)
                                result.append((person,r,o,sensor,treatment,mode,true,int(ix.sum()),int((pred[ix]==true).sum())))
    stats=pd.DataFrame(result,columns=['person','run','object','sensor','training','features','close','n','correct'])
    stats.to_csv(HERE/'outcomes.csv',index=False)
    print(stats.groupby(['sensor','features','training'])[['n','correct']].sum().assign(acc=lambda d:d.correct/d.n))
    print(pd.read_csv(HERE/'coverage.csv')[['labelled_events','candidate_pairs','eligible_pairs']].sum())


if __name__=='__main__':
    run(Path(sys.argv[1]))
