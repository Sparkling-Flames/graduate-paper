"""Exploratory 14-class check with no object identity supplied at test time."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from reversal import HERE,extract


def run(path):
    person,rec,obj,closed,x=map(np.array,zip(*extract(path)))
    names,kind=np.unique(obj,return_inverse=True)
    y=2*kind+closed
    signal=x[:,:,:12]
    sign=np.tile([1,1,1,-1,-1,-1],2)
    scores=[]
    for p in np.unique(person):
        tr,te=person!=p,person==p
        for mode in ['real','real_half','open_plain','open_physical','close_plain','close_physical']:
            if mode=='real': tx,ty=signal[tr],y[tr]
            elif mode=='real_half':
                keep=[]
                for o in names:
                    pairs=np.flatnonzero(tr & (obj==o)).reshape(-1,2)
                    keep.extend(pairs[np.arange(len(pairs)),np.arange(len(pairs))%2])
                tx,ty=signal[keep],y[keep]
            else:
                use=tr&(closed==int(mode.startswith('close')))
                base=signal[use]
                tx=np.concatenate([base,base[:,::-1,:]*(sign if 'physical' in mode else 1.)])
                ty=np.r_[y[use],y[use]^1]
            clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17)
            pred=clf.fit(tx.reshape(len(tx),-1),ty).predict(signal[te].reshape(te.sum(),-1))
            for k in np.unique(y[te]):
                take=y[te]==k
                scores.append((p,names[k//2],k%2,mode,take.sum(),sum(pred[take]==k),sum(pred[take]//2==k//2),sum(pred[take]%2==k%2)))
    d=pd.DataFrame(scores,columns=['person','object','close','training','n','correct','correct_object','correct_direction'])
    d.to_csv(HERE/'pooled14.csv',index=False)
    g=d.groupby(['object','close','training']).sum(numeric_only=True)
    print(g.groupby('training')[['n','correct','correct_object','correct_direction']].sum())
    print((g.correct/g.n).groupby('training').mean())


if __name__=='__main__':run(Path(sys.argv[1]))
