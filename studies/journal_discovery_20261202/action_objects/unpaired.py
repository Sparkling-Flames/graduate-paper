"""Train from independently eligible one-direction annotations; the paired cohort is used for test only."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from reversal import ARMS, HERE, OBJECTS, extract, phase_bins


def training_bank(path, source_direction):
    code_prefix = 404 if source_direction else 406
    rows=[]
    with ZipFile(path) as archive:
        for key in sorted(i for i in archive.namelist() if '-ADL' in i and i.endswith('.dat')):
            raw = np.loadtxt(archive.open(key),usecols=np.array([1,250,*ARMS])-1)
            t, annotation = raw[:,0], raw[:,1].astype(int)
            run=Path(key).stem
            for code,(name,_) in OBJECTS.items():
                # Only the supplied class predicate enters selection; the complementary label is never consulted.
                active = annotation == code_prefix*1000+code
                boundary=np.diff(np.r_[False,active,False].astype(int))
                for a,b in zip(np.flatnonzero(boundary==1),np.flatnonzero(boundary==-1)):
                    x=phase_bins(raw[a:b,2:],t[a:b])
                    if x is not None: rows.append((run[:2],name,x))
    return tuple(map(np.array,zip(*rows)))


def run(path):
    p,rec,obj,y,x=map(np.array,zip(*extract(path)))
    signs=np.tile([1,1,1,-1,-1,-1],2)
    out=[]
    for src in (0,1):
        tp,to,tx=training_bank(path,src)
        for person in np.unique(p):
            for fixture in np.unique(obj):
                te=(p==person)&(obj==fixture)
                if not te.any():continue
                train=tx[(tp!=person)&(to==fixture)]
                yl=np.repeat([src,1-src],len(train))
                for rule,sign in [('plain',np.ones(12)),('physical',signs)]:
                    features=np.concatenate([train,train[:,::-1,:]*sign])
                    clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
                    pred=clf.fit(features.reshape(len(features),-1),yl).predict(x[te,:,:12].reshape(te.sum(),-1))
                    for true in (0,1):
                        indices=y[te]==true
                        out.append((person,fixture,src,true,rule,len(tp),len(train),int(indices.sum()),int(sum(pred[indices]==true))))
    d=pd.DataFrame(out,columns=['held_person','object','source_is_close','target_is_close','reversal','all_source_events','training_source_events','n','correct'])
    d.to_csv(HERE/'unpaired_source.csv',index=False)
    print(d.groupby(['source_is_close','reversal','target_is_close'])[['n','correct']].sum())
    print(d.groupby('source_is_close').all_source_events.first())


if __name__=='__main__':run(Path(sys.argv[1]))
