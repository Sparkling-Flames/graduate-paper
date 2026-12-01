"""Counterpart-label scarcity at fixed human-label count per training fold and furniture."""
import sys
from pathlib import Path
from itertools import zip_longest

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from reversal import HERE, extract


def interleave(queues):
    return [x for part in zip_longest(*queues) for x in part if x is not None]


def schedule(p,records,ids,seed):
    rng=np.random.default_rng(seed)
    by_person=[]
    for user in rng.permutation(np.unique(p[ids])):
        theirs=ids[p[ids]==user]
        queues=[]
        for run in rng.permutation(np.unique(records[theirs])):
            queues.append(rng.permutation(theirs[records[theirs]==run]).tolist())
        by_person.append(interleave(queues))
    order=np.array(interleave(by_person))
    assert np.array_equal(np.sort(order),np.sort(ids))
    if len(np.unique(p[ids]))>=2:
        assert len(set(p[order[:2]]))==2
    return order


def predict_centroids(tx,ty,test):
    axes_std=tx.std(axis=(0,1)).clip(min=1e-8)
    classes=np.unique(ty)
    prototypes=np.stack([tx[ty==y].mean(axis=0) for y in classes])
    distances=np.square((test[:,None]-prototypes)/axes_std).mean(axis=(2,3))
    return classes[distances.argmin(axis=1)]


def evaluate_fold(person,fixture,p,records,obj,target,x):
    source=np.flatnonzero((p!=person)&(obj==fixture)&(target==0))
    test=np.flatnonzero((p==person)&(obj==fixture))
    assert (target[source+1]==1).all() and (records[source]==records[source+1]).all()
    if not len(test):return []
    res=[]
    for seed in [17,29,43]:
        order=schedule(p,records,source,seed)
        for budget,num in [('zero',0),('one',1),('two',2),('half',len(order)//2)]:
            selected=source+np.isin(source,order[:num])
            tx,ty=x[selected],target[selected]
            assert sum(ty)==num and len(ty)==len(source)
            for mode in ['real','plain','physical','real_balanced','real_centroid']:
                if mode=='real' or (mode=='real_balanced' and num==0):
                    bank,labels=tx,ty
                elif mode=='real_balanced':
                    duplicated=np.concatenate([np.resize(np.flatnonzero(ty==y),len(ty)) for y in [0,1]])
                    bank,labels=tx[duplicated],ty[duplicated]
                elif mode in ['plain','physical']:
                    sign=(np.tile([1,1,1,-1,-1,-1],2) if mode=='physical' else 1.)
                    bank,labels=np.concatenate([tx,tx[:,::-1,:]*sign]),np.r_[ty,1-ty]
                if mode=='real_centroid':
                    pred=predict_centroids(tx,ty,x[test])
                else:
                    model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
                    pred=model.fit(bank.reshape(len(bank),-1),labels).predict(x[test].reshape(len(test),-1))
                for y in [0,1]:
                    keep=target[test]==y
                    res.append((person,fixture,seed,budget,mode,len(source),num,y,int(keep.sum()),int((pred[keep]==y).sum())))
    return res


def main(path):
    p,r,obj,target,x=map(np.array,zip(*extract(path)))
    parts=Parallel(n_jobs=4,prefer='processes',max_nbytes=None)(
        delayed(evaluate_fold)(user,f,p,r,obj,target,x[:,:,:12]) for user in np.unique(p) for f in np.unique(obj))
    rows=pd.DataFrame([v for part in parts for v in part],columns=['held_person','furniture','start','budget','mode',
                   'real_labels','true_close_labels','is_close','test','correct'])
    rows.to_csv(HERE/'scarcity_folds.csv',index=False)
    g=rows.groupby(['start','budget','mode','is_close']).correct.sum().unstack()
    totals=g.rename(columns={0:'open_correct',1:'close_correct'}).assign(total_correct=g[0]+g[1])
    totals.to_csv(HERE/'scarcity_totals.csv')
    assert (rows.groupby(['start','budget','mode']).test.sum()==802).all()
    print(totals.groupby(['budget','mode']).agg(['min','max']).to_string())


if __name__=='__main__': main(Path(sys.argv[1]))
