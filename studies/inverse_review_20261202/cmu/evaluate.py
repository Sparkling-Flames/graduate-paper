"""Frozen CMU-MMAC inverse-action check. Inspect coverage before --score.

python evaluate.py --data data/inverse_review_20261202/cmu
python evaluate.py --data data/inverse_review_20261202/cmu --score
"""
from pathlib import Path
from zipfile import ZipFile
from itertools import zip_longest
import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OFFSETS = {'S07':508,'S08':300,'S09':226,'S12':400,'S13':290,'S14':386,'S16':168,
           'S17':236,'S18':316,'S19':354,'S20':212,'S22':262,'S24':360}
LABELS = {'open-fridge--':('fridge',0), 'close-fridge--':('fridge',1),
          'twist_off-cap--':('cap',0), 'twist_on-cap--':('cap',1)}
SIGNS = np.tile([1,1,1,-1,-1,-1],2)
GYROS = [3,4,5,9,10,11]
SHIFTS = [-.1,0.,.1]


def seconds(s):
    a,b,c,d = s.strip().split('_')
    return int(a)*3600 + int(b)*60 + int(c) + int(d)/(10**len(d))


def imu_read(path):
    d = pd.read_csv(path, sep=r'\s+', skiprows=1)
    expected = ['Accel_X','Accel_Y','Accel_Z','Roll','Pitch','Yaw']
    assert list(d.columns[:6]) == expected, (path,list(d.columns))
    t = np.array([seconds(s) for s in d.SysTime])
    x = d.iloc[:,:6].to_numpy(dtype=float)
    return t,x


def phase(t,x,a,b):
    if not (t[0] <= a < b <= t[-1]):
        return None,'outside_recording',0
    keep = (t>=a)&(t<=b)
    tt,xx = t[keep],x[keep]
    if len(tt)<8:return None,'fewer_than_8_samples',len(tt)
    if np.any(np.diff(tt)<=0):return None,'nonincreasing_event_time',len(tt)
    if np.any(np.isfinite(xx).mean(axis=0)<.8):return None,'less_than_80pct_finite',len(tt)
    target = np.linspace(tt[0],tt[-1],64)
    result = np.column_stack([np.interp(target,tt[np.isfinite(col)],col[np.isfinite(col)]) for col in xx.T])
    return result.reshape(16,4,6).mean(1),'eligible',len(tt)


def extract(data):
    headers = json.loads((HERE/'video_header_check.json').read_text())
    events,coverage,signals,accepted = [],[],[],[]
    for h in headers:
        person = h['person']
        manifest = json.loads((data/person/'manifest.json').read_text())
        assert person in OFFSETS
        consistent = h['timestamps'] == h['frames']+h['initial']
        assert h['consistent'] == consistent
        with ZipFile(data/f'{person}_Brownie.zip') as z:
            name = next(n for n in z.namelist() if n.endswith('/labels.dat'))
            ann = [line.split(maxsplit=2) for line in z.read(name).decode().splitlines()]
        if consistent:
            tsfile = data/person/'STime7150991-time-synch.txt'
            lines = tsfile.read_text().splitlines()
            frames = np.array([int(re.search(r'Frame:(\d+)',l).group(1)) for l in lines])
            stamps = np.array([seconds(l.split()[-1]) for l in lines])
            assert len(stamps)==h['timestamps'] and np.all(frames==np.arange(1,len(frames)+1))
            assert np.all(np.diff(stamps)>0)
            arms=[]
            for sensor in ['2794','3337']:
                names=[s['name'] for s in manifest['sources'] if Path(s['name']).name.startswith(sensor+'_')]
                assert len(names)==1
                f=data/person/names[0]
                t,x=imu_read(f)
                arms.append((t,x))
                signals.append(dict(person=person,sensor=sensor,file=names[0],samples=len(t),start=t[0],end=t[-1],
                                    finite_fraction=float(np.isfinite(x).mean()),nonpositive_dt=int((np.diff(t)<=0).sum()),
                                    median_dt=float(np.median(np.diff(t))),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        for row,(a,b,label) in enumerate(ann):
            if label not in LABELS:continue
            pair,y = LABELS[label]
            start_frame,end_frame = int(a),int(b)
            # AVI suffix counts removed prefix frames. Store one-based frame IDs;
            # the corresponding Python indexes below are K + offset + a - 2.
            full_start = h['initial']+OFFSETS[person]+start_frame-1
            full_end = h['initial']+OFFSETS[person]+end_frame-1
            base=dict(event_id=f'{person}_{row:03d}',person=person,pair=pair,label=label,truth=y,
                      annotation_start=start_frame,annotation_end=end_frame,initial=h['initial'],offset=OFFSETS[person],
                      full_start=full_start,full_end=full_end)
            reason=''
            if not consistent:reason='inconsistent_video_timestamp_count'
            elif not (1<=full_start<full_end<=len(stamps)):reason='annotation_outside_camera_timestamps'
            start=end=float('nan')
            if not reason:start,end=stamps[full_start-1],stamps[full_end-1]
            e={**base,'start_seconds':start,'end_seconds':end,'duration':end-start}
            waves={}
            for shift in SHIFTS:
                ss=[];ns=[];why=reason
                if not why:
                    for t,x in arms:
                        wave,msg,n=phase(t,x,start+shift,end+shift)
                        ns.append(n)
                        if wave is None:why=msg
                        ss.append(wave)
                    if not why:waves[shift]=np.concatenate(ss,axis=1)
                coverage.append({**e,'shift':shift,'eligible':not bool(why),'reason':why or 'eligible',
                                 'arm2794_samples':ns[0] if ns else 0,'arm3337_samples':ns[1] if ns else 0})
            e['common_eligible'] = len(waves)==len(SHIFTS)
            events.append(e)
            if e['common_eligible']:accepted.append((e,waves))
    pd.DataFrame(events).to_csv(HERE/'eval_events.csv',index=False)
    pd.DataFrame(coverage).to_csv(HERE/'eval_coverage.csv',index=False)
    pd.DataFrame(signals).to_csv(HERE/'eval_signals.csv',index=False)
    meta=pd.DataFrame([e for e,_ in accepted])
    print('Coverage by pair, direction, common eligibility:',flush=True)
    print(pd.DataFrame(events).groupby(['pair','truth','common_eligible']).size().to_string(),flush=True)
    print('All boundary-shift eligibility reasons:',flush=True)
    print(pd.DataFrame(coverage).groupby(['shift','reason']).size().to_string(),flush=True)
    print('Accepted people:',','.join(sorted(meta.person.unique())),flush=True)
    waves={shift:np.stack([w[shift] for _,w in accepted]) for shift in SHIFTS}
    return meta,waves


def proto_predict(tx,ty,test,kind='phase'):
    scale=tx.std(axis=(0,1)).clip(min=1e-8)
    classes=np.unique(ty)
    centers=np.stack([tx[ty==y].mean(0) for y in classes])
    if kind=='phase':
        distance=((test[:,None]-centers[None])/scale)**2
        distance=distance.mean((2,3))
    else:
        cols=GYROS if kind=='gyromean6' else np.arange(12)
        a=test.mean(1)[:,cols]
        b=centers.mean(1)[:,cols]
        distance=(((a[:,None]-b[None])/scale[cols])**2).mean(2)
    return classes[distance.argmin(1)]


def source_proto(tx,source,test,kind):
    # Prototype-only physical prior; scale always uses genuine source data.
    scale=tx.std(axis=(0,1)).clip(min=1e-8)
    center=tx.mean((0,1))
    centers=np.stack([center,center*SIGNS])
    cols=GYROS if kind=='gyromean6' else np.arange(12)
    dist=(((test.mean(1)[:,None,cols]-centers[None,:,cols])/scale[cols])**2).mean(2)
    return np.array([source,1-source])[dist.argmin(1)]


def et_predict(tx,ty,test):
    clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
    return clf.fit(tx.reshape(len(tx),-1),ty).predict(test.reshape(len(test),-1))


def linear_predict(tx,ty,test):
    clf=make_pipeline(StandardScaler(),LinearSVC(C=1,class_weight='balanced',random_state=17,max_iter=20000,dual='auto'))
    return clf.fit(tx.reshape(len(tx),-1),ty).predict(test.reshape(len(test),-1))


def replacements(meta,train,source,seed):
    rng=np.random.default_rng(seed)
    queues=[]
    for p in rng.permutation(meta.iloc[train].person.unique()):
        ix=train[meta.iloc[train].person.to_numpy()==p]
        a=ix[meta.iloc[ix].truth.to_numpy()==source]
        b=ix[meta.iloc[ix].truth.to_numpy()!=source]
        queues.append(list(zip(a,b)))
    return [item for items in zip_longest(*queues) for item in items if item is not None]


def score_fold(meta,x,shift,pair,held):
    train=np.flatnonzero((meta.pair==pair)&(meta.person!=held))
    test=np.flatnonzero((meta.pair==pair)&(meta.person==held))
    y=meta.truth.to_numpy()
    rows=[];budget_rows=[]
    def add(pred,family,source,budget,seed,method,selected,opposite):
        for k,yp in zip(test,pred):
            rows.append(dict(shift=shift,pair=pair,held_person=held,family=family,source_direction=source,budget=budget,
                             seed=seed,method=method,real_labels=len(selected),real_opposite=opposite,
                             event_id=meta.iloc[k].event_id,truth=int(y[k]),prediction=int(yp),correct=int(y[k]==yp)))
    add(et_predict(x[train],y[train],x[test]),'full_real',-1,'full',17,'tree',train,int(sum(y[train]==1)))
    for source in [0,1]:
        ids=train[y[train]==source]
        tx=x[ids]
        for method in ['plain','physical','sign_only']:
            rev=tx*SIGNS if method=='sign_only' else tx[:,::-1]*(SIGNS if method=='physical' else 1.)
            bank=np.concatenate([tx,rev]);labels=np.repeat([source,1-source],len(tx))
            add(et_predict(bank,labels,x[test]),'source_only',source,'zero',17,'tree_'+method,ids,0)
        for kind in ['mean12','gyromean6']:
            add(source_proto(tx,source,x[test],kind),'source_only',source,'zero',17,'prototype_physical_'+kind,ids,0)
        for seed in [17,29,43]:
            candidates=replacements(meta,train,source,seed)
            for budget,n in [('two',2),('half',len(ids)//2)]:
                if len(candidates)<n:
                    budget_rows.append(dict(shift=shift,pair=pair,held_person=held,source_direction=source,seed=seed,
                                            budget=budget,requested=n,available=len(candidates),status='insufficient_replacements'))
                    continue
                selected=ids.copy()
                for old,new in candidates[:n]:selected[np.flatnonzero(selected==old)[0]]=new
                assert len(np.unique(selected))==len(ids) and sum(y[selected]!=source)==n
                assert held not in set(meta.iloc[selected].person)
                budget_rows.append(dict(shift=shift,pair=pair,held_person=held,source_direction=source,seed=seed,budget=budget,
                                        requested=n,available=len(candidates),status='eligible',
                                        selected_events=';'.join(meta.iloc[selected].event_id)))
                a,b=x[selected],y[selected]
                for method in ['real','plain','physical']:
                    if method=='real':bank,labels=a,b
                    else:bank,labels=np.concatenate([a,a[:,::-1]*(SIGNS if method=='physical' else 1.)]),np.r_[b,1-b]
                    add(et_predict(bank,labels,x[test]),'fixed_budget',source,budget,seed,'tree_'+method,selected,n)
                add(linear_predict(a,b,x[test]),'fixed_budget',source,budget,seed,'linear_real',selected,n)
                for kind in ['phase','mean12','gyromean6']:
                    add(proto_predict(a,b,x[test],kind),'fixed_budget',source,budget,seed,'prototype_real_'+kind,selected,n)
    return rows,budget_rows


def run_scores(meta,waves):
    parts=Parallel(n_jobs=4)(delayed(score_fold)(meta,waves[shift],shift,pair,held)
                            for shift in SHIFTS for pair in sorted(meta.pair.unique())
                            for held in sorted(meta[meta.pair==pair].person.unique()))
    d=pd.DataFrame([r for rows,_ in parts for r in rows])
    budgets=pd.DataFrame([r for _,rows in parts for r in rows])
    d.to_csv(HERE/'eval_predictions.csv.gz',index=False,compression='gzip')
    budgets.to_csv(HERE/'eval_label_budgets.csv',index=False)
    keys=['shift','pair','held_person','family','source_direction','budget','seed','method','truth']
    folds=d.groupby(keys,as_index=False).agg(n=('correct','size'),correct=('correct','sum'))
    folds.to_csv(HERE/'eval_folds.csv',index=False)
    summary=folds.groupby([k for k in keys if k!='held_person'],as_index=False)[['n','correct']].sum()
    summary['recall']=summary.correct/summary.n
    summary.to_csv(HERE/'eval_summary.csv',index=False)
    totals=summary.groupby(['shift','pair','family','source_direction','budget','seed','method'],as_index=False)[['n','correct']].sum()
    totals['accuracy']=totals.correct/totals.n
    totals.to_csv(HERE/'eval_totals.csv',index=False)
    assert not d.duplicated(['shift','pair','family','source_direction','budget','seed','method','event_id']).any()
    assert d.correct.eq((d.truth==d.prediction).astype(int)).all()
    print('Primary nominal-boundary results:',flush=True)
    print(totals[totals['shift']==0].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--score',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        meta,waves=extract(args.data)
        if args.score:run_scores(meta,waves)
