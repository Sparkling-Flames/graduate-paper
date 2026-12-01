"""Post-main-result four-label check with within-person class balance."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from evaluate import HERE, SHIFTS, SIGNS, extract, et_predict, linear_predict, proto_predict


def one(meta,x,shift,pair,held):
    train=np.flatnonzero((meta.pair==pair)&(meta.person!=held))
    test=np.flatnonzero((meta.pair==pair)&(meta.person==held))
    y=meta.truth.to_numpy()
    available=[]
    for person in sorted(meta.iloc[train].person.unique()):
        ids=train[meta.iloc[train].person.to_numpy()==person]
        if set(y[ids])=={0,1}:available.append(person)
    assert len(available)>=2
    rows=[]; selections=[]
    for seed in [17,29,43]:
        chosen_people=np.random.default_rng(seed).permutation(available)[:2]
        selected=[]
        for person in chosen_people:
            ids=train[meta.iloc[train].person.to_numpy()==person]
            for direction in [0,1]:selected.append(ids[y[ids]==direction][0])
        selected=np.array(selected)
        tx,ty=x[selected],y[selected]
        assert len(selected)==4 and np.array_equal(ty,[0,1,0,1])
        assert len(set(meta.iloc[selected].person))==2 and held not in set(meta.iloc[selected].person)
        selections.append(dict(shift=shift,pair=pair,held_person=held,seed=seed,real_labels=4,
                               chosen_people=';'.join(chosen_people),selected_events=';'.join(meta.iloc[selected].event_id)))
        for method in ['tree_real','tree_plain','tree_physical','linear_real','prototype_real_phase','prototype_real_mean12','prototype_real_gyromean6']:
            if method.startswith('tree'):
                if method=='tree_real':bank,labels=tx,ty
                else:bank,labels=np.concatenate([tx,tx[:,::-1]*(SIGNS if method=='tree_physical' else 1.)]),np.r_[ty,1-ty]
                pred=et_predict(bank,labels,x[test])
            elif method=='linear_real':pred=linear_predict(tx,ty,x[test])
            else:pred=proto_predict(tx,ty,x[test],method.removeprefix('prototype_real_'))
            for k,yp in zip(test,pred):
                rows.append(dict(shift=shift,pair=pair,held_person=held,seed=seed,method=method,real_labels=4,
                                 event_id=meta.iloc[k].event_id,truth=int(y[k]),prediction=int(yp),correct=int(y[k]==yp)))
    return rows,selections


def main(data):
    meta,waves=extract(data)
    parts=Parallel(n_jobs=4)(delayed(one)(meta,waves[shift],shift,pair,held) for shift in SHIFTS
                            for pair in sorted(meta.pair.unique()) for held in sorted(meta[meta.pair==pair].person.unique()))
    d=pd.DataFrame([r for rows,_ in parts for r in rows])
    choices=pd.DataFrame([r for _,rows in parts for r in rows])
    d.to_csv(HERE/'eval_four_predictions.csv.gz',index=False,compression='gzip')
    choices.to_csv(HERE/'eval_four_label_budgets.csv',index=False)
    keys=['shift','pair','held_person','seed','method','truth']
    folds=d.groupby(keys,as_index=False).agg(n=('correct','size'),correct=('correct','sum'))
    folds.to_csv(HERE/'eval_four_folds.csv',index=False)
    summary=folds.groupby([k for k in keys if k!='held_person'],as_index=False)[['n','correct']].sum()
    summary['recall']=summary.correct/summary.n
    summary.to_csv(HERE/'eval_four_summary.csv',index=False)
    totals=summary.groupby(['shift','pair','seed','method'],as_index=False)[['n','correct']].sum()
    totals['accuracy']=totals.correct/totals.n
    totals.to_csv(HERE/'eval_four_totals.csv',index=False)
    assert not d.duplicated(['shift','pair','seed','method','event_id']).any()
    assert d[d.pair=='fridge'].groupby(['shift','seed','method']).size().eq(24).all()
    assert d[d.pair=='cap'].groupby(['shift','seed','method']).size().eq(23).all()
    print('Exploratory four-label nominal results:',flush=True)
    print(totals[totals['shift']==0].to_string(index=False),flush=True)
    print('Nominal seed ranges:',flush=True)
    print(totals[totals['shift']==0].groupby(['pair','method']).correct.agg(['min','max']).to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):main(a.data)
