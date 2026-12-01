"""Vary total real-label count while retaining two close examples per fixture."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from audit import HERE, SIGNS, scarcity, fit_predict


def one(person, fixture, p, r, obj, y, x):
    source = np.flatnonzero((p != person) & (obj == fixture) & (y == 0))
    test = np.flatnonzero((p == person) & (obj == fixture))
    rows = []
    for seed in [17, 29, 43]:
        order = scarcity.schedule(p, r, source, seed)
        for budget in [4, 8, 16]:
            assert len(order) >= budget
            selected = order[:budget].copy()
            selected[:2] += 1
            tx, ty = x[selected], y[selected]
            assert ty.sum() == 2
            for model, augmentation in [('et','real'),('et','plain'),('et','physical'),('linear','real'),('linear','physical')]:
                if augmentation == 'real':
                    train, labels = tx, ty
                else:
                    sign = SIGNS if augmentation == 'physical' else np.ones(12)
                    train, labels = np.concatenate([tx, tx[:,::-1]*sign]), np.r_[ty,1-ty]
                pred = fit_predict(train, labels, x[test], model, 'phase')
                for k, yp in zip(test, pred):
                    rows.append((person,fixture,seed,budget,model,augmentation,int(k),r[k],int(y[k]),int(yp)))
    return rows


def main(cache):
    data = np.load(cache)
    p,r,obj,y,x = (data[k] for k in ['p','r','obj','y','x'])
    parts = Parallel(n_jobs=4)(delayed(one)(u,f,p,r,obj,y,x) for u in np.unique(p) for f in np.unique(obj))
    d = pd.DataFrame([v for part in parts for v in part], columns=['person','fixture','seed','budget','model','augmentation','event_id','run','truth','prediction'])
    d['correct'] = (d.truth==d.prediction).astype(int)
    d.to_csv(HERE/'small_budget_predictions.csv.gz', index=False, compression='gzip')
    folds = d.groupby(['person','fixture','seed','budget','model','augmentation','truth'],as_index=False).agg(n=('correct','size'),correct=('correct','sum'))
    folds.to_csv(HERE/'small_budget_folds.csv',index=False)
    totals = folds.groupby(['seed','budget','model','augmentation','truth']).correct.sum().unstack()
    totals.columns = ['open_correct','close_correct']
    totals['total_correct'] = totals.sum(axis=1)
    totals.to_csv(HERE/'small_budget_totals.csv')
    assert d.groupby(['seed','budget','model','augmentation']).size().eq(802).all()
    print(totals.groupby(['budget','model','augmentation']).agg(['min','max']).to_string())


if __name__ == '__main__':
    with threadpool_limits(limits=1):main(Path(sys.argv[1]))
