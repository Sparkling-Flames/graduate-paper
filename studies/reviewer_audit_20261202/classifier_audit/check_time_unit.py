"""Read-only independent input, boundary, and score checks for the time/unit study."""
import ast
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
CACHE=ROOT/'data/reviewer_20261202'
OUT=ROOT/'studies/reviewer_audit_20261202/time_unit'


def score(y,pred,labels):
    idx={v:i for i,v in enumerate(labels)}
    c=np.zeros((len(labels),len(labels)),int)
    np.add.at(c,([idx[v] for v in y],[idx[v] for v in pred]),1)
    diag=np.diag(c);denom=c.sum(0)+c.sum(1)
    f=np.divide(2*diag,denom,out=np.zeros(len(labels),float),where=denom>0)
    return {'accuracy':np.trace(c)/c.sum(),'macro_f1':f.mean()}


def run():
    summary={'review_date':'2026-12-02','source_commit':'a0b7f45daa7b51e890f826b658fbafd2b90312f6',
             'atol':1e-4,'rtol':1e-4}
    # The initial official-feature comparison is repeated here for reproducibility.
    sample=pd.read_csv(CACHE/'attoumi_sample.csv').reset_index(names='record')
    expected=pd.read_csv(ROOT/'studies/imu_next/classifier/record_support.csv')
    cols=['record','person','platform','label']
    pd.testing.assert_frame_equal(sample.rename(columns={'classe':'label'})[cols],expected[cols],check_dtype=False)
    rows=[];boundary=[];key='raw_acc:magnitude_stats:mean'
    with ZipFile(CACHE/'features.zip') as z:
        files={Path(n).name.split('.')[0]:n for n in z.namelist() if n.endswith('.csv.gz')}
        for uid,g in sample.groupby('uid'):
            f=pd.read_csv(z.open(files[uid]),compression='gzip',usecols=['timestamp',key]).set_index('timestamp')
            assert f.index.is_unique
            for r in g.itertuples():
                raw=np.loadtxt(CACHE/'raw_acc'/f'{r.record:04}.dat')
                t=raw[:,0]-raw[0,0]; a=raw[:,1:]
                mean=np.linalg.norm(a,axis=1).mean();known=float(f.loc[r.timestamp,key])
                common=mean/9.80665 if r.platform=='android' else mean
                rows.append(dict(record=r.record,person=r.person,platform=r.platform,ratio=mean/known,
                                 abs_error=abs(common-known),rel_error=abs(common-known)/abs(known),
                                 passed=bool(np.isclose(common,known,atol=1e-4,rtol=1e-4))))
                left=t[t<=12]; j=np.searchsorted(t,12,side='right')
                valid=bool(len(raw)>=600 and np.isfinite(raw).all() and np.all(np.diff(t)>0)
                           and t[-1]>=12 and np.diff(left).max(initial=0)<=.15)
                boundary.append(dict(record=r.record,person=r.person,platform=r.platform,eligible=valid,
                    crossgap=float(t[j]-t[j-1]) if j<len(t) else np.nan,
                    tail=float(max(0,11.99-left[-1])),grid_tail=int((np.arange(1200)/100>left[-1]).sum())))
    d=pd.DataFrame(rows);b=pd.DataFrame(boundary)
    assert d.passed.all()
    summary.update(matched_records=len(d),matched_people=int(d.person.nunique()),all_passed_tolerance=bool(d.passed.all()))
    summary['platforms']={p:{'records':len(g),'people':int(g.person.nunique()),
        'raw_official_ratio_min':float(g.ratio.min()),'raw_official_ratio_max':float(g.ratio.max()),
        'max_absolute_error_after_known_conversion':float(g.abs_error.max()),
        'max_relative_error_after_known_conversion':float(g.rel_error.max()),'failed_tolerance':int((~g.passed).sum())}
        for p,g in d.groupby('platform')}
    inv=pd.read_csv(OUT/'eligibility.csv')
    assert set(inv.query("status == 'eligible'").record)==set(b.loc[b.eligible,'record'])
    summary.pop('time_boundary',None)
    summary['eligible_time_boundary']={p:{'records':len(g),'people':int(g.person.nunique()),
        'maximum_gap_crossing12_seconds':float(g.crossgap.max()),'crossing_gap_above150ms':int(g.crossgap.gt(.15).sum()),
        'records_with_constant_tail':int(g.grid_tail.gt(0).sum()),'maximum_constant_tail_seconds':float(g['tail'].max()),
        'maximum_constant_tail_grid_samples':int(g.grid_tail.max())} for p,g in b[b.eligible].groupby('platform')}

    tree=ast.parse(''.join(json.loads((CACHE/'Attoumi2025_feature_extraction.ipynb').read_text())['cells'][0]['source']))
    fn,=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='extract_features']
    namespace={'pd':pd,'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'author_extractor','exec'),namespace)
    f=namespace['extract_features']; normal_checks=[]
    for r in sample.query("platform == 'android'").groupby('person',sort=True).first().reset_index().itertuples():
        a=np.loadtxt(CACHE/'raw_acc'/f'{r.record:04}.dat')[:,1:]
        for w in range(3):
            x=a[w*200:(w+1)*200];y=x/9.80665
            xn=x/np.sqrt(np.mean(x*x));yn=y/np.sqrt(np.mean(y*y))
            xf=f(pd.DataFrame(xn,columns=['X','Y','Z']),0,200).to_numpy()[0]
            yf=f(pd.DataFrame(yn,columns=['X','Y','Z']),0,200).to_numpy()[0]
            assert np.isclose(xf,yf,rtol=1e-7,atol=1e-10).all()
            normal_checks.append(float(np.max(abs(xf-yf)/(1+abs(xf)))))
    summary['normalized_feature_spot_check']={'selection':'first archived record of each of 24 Android participants; all three legacy windows',
        'windows':len(normal_checks),'features_per_window':66,'maximum_scaled_absolute_difference':max(normal_checks),'all_passed':True}

    meta=pd.read_csv(OUT/'window_inventory.csv');p=pd.read_csv(OUT/'predictions_seed1.csv.gz');s=pd.read_csv(OUT/'scores.csv')
    assert meta.groupby('person').fold.nunique().eq(1).all()
    assert meta.groupby('record').size().eq(3).all()
    assert not meta.duplicated(['record','win']).any()
    joined=p.merge(meta,on=['record','win'],validate='many_to_one',suffixes=['','_source'])
    assert len(joined)==len(p)
    for name in ['person','platform','label','fold']:
        assert joined[name].eq(joined[name+'_source']).all()
    labels=sorted(meta.label.unique());assert len(labels)==15
    max_error=0;checks=0
    for method,g in p.groupby('method'):
        official=g[g.split.str.startswith('official_fold_')]
        assert len(official)==len(meta) and not official.duplicated(['record','win']).any()
        assert set(zip(official.record,official.win))==set(zip(meta.record,meta.win))
        assert official.split.eq('official_fold_'+official.fold.astype(str)).all()
        for target in ['android','iphone']:
            q=g[g.split.eq('to_'+target)];assert q.platform.eq(target).all()
            assert set(zip(q.record,q.win))==set(zip(meta.loc[meta.platform.eq(target),'record'],meta.loc[meta.platform.eq(target),'win']))
        for split,q in [('official_pooled',official),('to_android',g[g.split.eq('to_android')]),('to_iphone',g[g.split.eq('to_iphone')])]:
            scored=score(q.label,q.prediction,labels);archived=s[(s.seed==1)&s.method.eq(method)&s.split.eq(split)].iloc[0]
            assert len(q)==archived.windows and q.person.nunique()==archived.people
            for name,value in scored.items():max_error=max(max_error,abs(value-archived[name]))
            checks+=1
    assert max_error<1e-12
    agg=s.groupby(['split','method']).macro_f1.mean()
    old=pd.read_csv(OUT/'summary.csv').set_index(['split','method']).macro_f1_mean
    assert np.allclose(agg,old,rtol=0,atol=1e-15)
    summary['prediction_audit']={'seed1_metric_rows':checks,'maximum_metric_absolute_difference':max_error,
        'all_seeds_aggregate_rows':len(agg),'people':int(meta.person.nunique()),'recordings':int(meta.record.nunique()),
        'windows':len(meta),'methods':int(p.method.nunique()),'saved_prediction_rows':len(p),'all_checks_passed':True}
    (OUT/'independent_input_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
