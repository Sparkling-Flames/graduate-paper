"""Unit x elapsed-time factorial using matched real recordings and source code."""
import argparse
import ast
import json
import platform
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

HERE=Path(__file__).resolve().parent
G=9.80665
POWERS=np.repeat([1,1,1,1,1,1,1,1,0,0,2,1,2,0,0,3,4,1,1,1,1,0],3)


def extractor(cache):
    nb=json.loads((Path(cache)/'Attoumi2025_feature_extraction.ipynb').read_text())
    tree=ast.parse(''.join(nb['cells'][0]['source']))
    fn,=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='extract_features']
    ns={'np':np,'pd':pd}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'pinned_extractor','exec'),ns)
    return ns['extract_features']


def process(row,cache):
    raw=np.loadtxt(Path(cache)/'raw_acc'/f'{row.record:04}.dat')
    t=raw[:,0]-raw[0,0]; a=raw[:,1:]
    reason='eligible'
    if raw.ndim!=2 or raw.shape[1]!=4 or len(raw)<600: reason='short_or_bad_shape'
    elif not np.isfinite(raw).all(): reason='nonfinite'
    elif np.any(np.diff(t)<=0): reason='nonincreasing_clock'
    elif t[-1]<12: reason='less_than_12s'
    elif np.diff(t[t<=12]).max(initial=0)>.15: reason='gap_over_150ms'
    item=dict(record=int(row.record),person=int(row.person),platform=row.platform,label=row.classe,
              status=reason,samples=len(raw),duration_seconds=float(t[-1]),
              first_600_span=float(t[min(599,len(t)-1)]),
              median_interval=float(np.median(np.diff(t))))
    if reason!='eligible': return item,[],{},[]
    keep=t<=12
    grid=np.arange(1200)/100
    dense=np.column_stack([np.interp(grid,t[keep],a[keep,j]) for j in range(3)])
    # Line extension avoids introducing a zero-gravity jump at the segment ends.
    timed=resample_poly(dense,1,5,axis=0,padtype='line')
    assert timed.shape==(240,3)
    f=extractor(str(cache)); output={}; checks=[]
    factor=1/G if row.platform=='android' else 1.
    for timing,values,n in [('legacy',a[:600],200),('timed',timed,80)]:
        frame=pd.DataFrame(values,columns=['X','Y','Z'])
        converted=frame*factor
        native,common,normal=[] ,[],[]
        for win in range(3):
            start,end=win*n,(win+1)*n
            base=f(frame,start,end).iloc[0].to_numpy(float)
            conv=f(converted,start,end).iloc[0].to_numpy(float)
            rms=float(np.sqrt(np.mean(values[start:end]**2)))
            assert rms>0
            scaled=frame.copy()
            scaled.iloc[start:end]=frame.iloc[start:end]/rms
            norm=f(scaled,start,end).iloc[0].to_numpy(float)
            expected=base*factor**POWERS
            err=np.abs(conv-expected)/(1+np.abs(expected))
            checks.append(dict(record=row.record,timing=timing,win=win,
                max_scaled_feature_error=float(err.max()),
                outside_tolerance=int((~np.isclose(conv,expected,rtol=1e-7,atol=1e-10)).sum()),
                max_normalized_signal_difference=float(np.max(np.abs(
                    values[start:end]/rms-(values[start:end]*factor)/np.sqrt(np.mean((values[start:end]*factor)**2)))))))
            native.append(base);common.append(conv);normal.append(norm)
        output[timing+'_native']=np.array(native)
        output[timing+'_common_g']=np.array(common)
        output[timing+'_rms_normalized']=np.array(normal)
    finite=all(np.isfinite(v).all() for v in output.values())
    if not finite:
        item['status']='nonfinite_features'
        return item,[],{},checks
    meta=[dict(record=row.record,person=row.person,platform=row.platform,label=row.classe,win=w) for w in range(3)]
    return item,meta,output,checks


def prepare(cache):
    sample=pd.read_csv(cache/'attoumi_sample.csv').reset_index(names='record')
    results=Parallel(n_jobs=4,verbose=5)(delayed(process)(row,cache) for row in sample.itertuples(index=False))
    inventory=pd.DataFrame([r[0] for r in results])
    inventory.to_csv(HERE/'eligibility.csv',index=False)
    meta=pd.DataFrame([x for r in results for x in r[1]])
    with ZipFile(cache/'partition.zip') as z:
        folds={uid:int(re.search(r'fold_(\d+)',name)[1]) for name in z.namelist()
               if '_test_' in name for uid in z.read(name).decode().split()}
    person_fold=sample.assign(fold=sample.uid.map(folds)).drop_duplicates('person').set_index('person').fold
    meta['fold']=meta.person.map(person_fold)
    meta.to_csv(HERE/'window_inventory.csv',index=False)
    methods=next(r[2].keys() for r in results if r[2])
    arrays={m:np.concatenate([r[2][m] for r in results if r[2]]) for m in methods}
    np.savez_compressed(cache/'time_unit_features.npz',**arrays)
    pd.DataFrame([c for r in results for c in r[3]]).to_csv(HERE/'equivariance_checks.csv',index=False)
    inventory.groupby(['platform','status']).agg(records=('record','size'),people=('person','nunique')).to_csv(HERE/'support_summary.csv')
    print('Feature preparation complete',meta.shape,flush=True)
    return meta,arrays


def split_sets(meta):
    for fold in sorted(meta.fold.unique()):
        test=(meta.fold==fold).to_numpy()
        yield 'official_fold_'+str(fold),~test,test
    for target in ['android','iphone']:
        test=(meta.platform==target).to_numpy()
        yield 'to_'+target,~test,test


def train(meta,arrays):
    labels=sorted(meta.label.unique()); assert len(labels)==15
    y=meta.label.to_numpy(); rows=[]; saved=[]
    plans=list(split_sets(meta))
    for seed in range(1,21):
        pooled={m:np.empty(len(meta),dtype=object) for m in arrays}
        seen=np.zeros(len(meta),int)
        for split,tr,te in plans:
            assert not set(meta.person[tr])&set(meta.person[te])
            if split.startswith('official'): seen[te]+=1
            for method,x in arrays.items():
                clf=ExtraTreesClassifier(n_estimators=8,criterion='entropy',class_weight='balanced',
                    max_features='sqrt',random_state=seed,n_jobs=1)
                pred=clf.fit(x[tr],y[tr]).predict(x[te])
                if split.startswith('official'):
                    pooled[method][te]=pred
                else:
                    rows.append(dict(seed=seed,split=split,method=method,windows=int(te.sum()),
                        people=meta.person[te].nunique(),accuracy=accuracy_score(y[te],pred),
                        macro_f1=f1_score(y[te],pred,labels=labels,average='macro',zero_division=0)))
                if seed==1:
                    p=meta.loc[te].copy();p['split']=split;p['method']=method;p['prediction']=pred
                    saved.append(p)
        assert np.all(seen==1)
        for method,pred in pooled.items():
            rows.append(dict(seed=seed,split='official_pooled',method=method,windows=len(meta),
                people=meta.person.nunique(),accuracy=accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,labels=labels,average='macro',zero_division=0)))
        if seed%5==0: print('Scored seeds',seed,flush=True)
    scores=pd.DataFrame(rows);scores.to_csv(HERE/'scores.csv',index=False)
    pd.concat(saved,ignore_index=True).to_csv(HERE/'predictions_seed1.csv.gz',index=False)
    scores.groupby(['split','method']).agg(macro_f1_mean=('macro_f1','mean'),
        macro_f1_min=('macro_f1','min'),macro_f1_max=('macro_f1','max'),
        accuracy_mean=('accuracy','mean'),windows=('windows','first'),people=('people','first')).to_csv(HERE/'summary.csv')
    pivot=scores.pivot(index=['seed','split'],columns='method',values='macro_f1')
    pairs={
        'unit_at_legacy':('legacy_common_g','legacy_native'),
        'unit_at_timed':('timed_common_g','timed_native'),
        'time_at_native':('timed_native','legacy_native'),
        'time_at_common_g':('timed_common_g','legacy_common_g'),
        'rms_vs_common_legacy':('legacy_rms_normalized','legacy_common_g'),
        'rms_vs_common_timed':('timed_rms_normalized','timed_common_g')}
    effects=[]
    for name,(a,b) in pairs.items():
        diff=(pivot[a]-pivot[b]).rename('delta').reset_index();diff['comparison']=name;effects.append(diff)
    inter=((pivot.timed_common_g-pivot.timed_native)-(pivot.legacy_common_g-pivot.legacy_native)).rename('delta').reset_index()
    inter['comparison']='unit_time_interaction';effects.append(inter)
    effects=pd.concat(effects);effects.to_csv(HERE/'paired_seed_effects.csv',index=False)
    effects.groupby(['split','comparison']).agg(delta_mean=('delta','mean'),delta_min=('delta','min'),
        delta_max=('delta','max'),positive_seeds=('delta',lambda x:int((x>0).sum())),seeds=('delta','size')).to_csv(HERE/'effect_summary.csv')
    print(scores.groupby(['split','method']).macro_f1.mean().unstack().round(4).to_string(),flush=True)


def main(cache,features_only):
    if (cache/'time_unit_features.npz').exists() and (HERE/'window_inventory.csv').exists():
        meta=pd.read_csv(HERE/'window_inventory.csv')
        with np.load(cache/'time_unit_features.npz') as a: arrays={k:a[k] for k in a.files}
    else: meta,arrays=prepare(cache)
    (HERE/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        method='Matched recording exploratory factorial; not original-paper score replication'),indent=2)+'\n')
    if not features_only: train(meta,arrays)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);ap.add_argument('--features-only',action='store_true')
    a=ap.parse_args();main(a.cache,a.features_only)
