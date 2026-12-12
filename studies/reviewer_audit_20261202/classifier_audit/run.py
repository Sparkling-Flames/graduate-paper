"""Independently audit public predictions; never train on or modify old results."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / 'studies/imu_next'
METHODS = ['native', 'common_g', 'context_only', 'native_acc_only',
           'common_g_acc_only', 'invariant_plus_context']
SPLITS = ['random_rows', 'group_recordings', 'official_pooled', 'to_android', 'to_iphone']


def cm(y, pred, labels):
    ids = {v: i for i, v in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(mat, ([ids[v] for v in y], [ids[v] for v in pred]), 1)
    return mat


def stats(mat):
    diagonal = np.diagonal(mat, axis1=-2, axis2=-1)
    denom = mat.sum(-2) + mat.sum(-1)
    f = np.divide(2*diagonal, denom, out=np.zeros_like(denom, dtype=float), where=denom>0)
    return np.stack([diagonal.sum(-1)/mat.sum(axis=(-2,-1)), f.mean(-1)], axis=-1)


def run():
    p = pd.read_csv(SRC / 'classifier/predictions.csv')
    labels = sorted(p.label.unique())
    assert len(labels) == 15
    unit = p[p.split.str.startswith('official_fold')].copy()
    assert not unit.duplicated(['record', 'win']).any()
    assert len(unit) == 4144 and unit.record.nunique() == 1036 and unit.person.nunique() == 57
    for _, rec in unit.groupby('record'):
        assert rec[['person', 'platform', 'label', 'fold']].nunique().eq(1).all()
        assert sorted(rec.win) == [0, 1, 2, 3]
    orig = pd.read_csv(SRC / 'classifier/metrics.csv').set_index(['split','method'])
    unit['split'] = 'official_pooled'
    allp = pd.concat([p, unit], ignore_index=True)
    errors = []
    recomputed = []
    for split, g in allp.groupby('split'):
        for method in METHODS:
            matrix = cm(g.label, g[method], labels)
            acc, f1 = stats(matrix)
            eq_acc = g.assign(correct=g.label.eq(g[method])).groupby('person').correct.mean().mean()
            row = dict(split=split, method=method, n=len(g), subjects=g.person.nunique(),
                       correct=int(np.trace(matrix)), accuracy=acc, macro_f1_15=f1,
                       subject_equal_accuracy=eq_acc)
            recomputed.append(row)
            for key in ['n','subjects','correct','accuracy','macro_f1_15','subject_equal_accuracy']:
                errors.append(abs(row[key]-orig.loc[(split,method), key]))
    assert max(errors) < 1e-12
    pd.DataFrame(recomputed).to_csv(HERE/'recomputed_metrics.csv',index=False)

    archived_changes=pd.read_csv(SRC/'classifier/paired_changes.csv').set_index('split')
    archived_splits=pd.read_csv(SRC/'classifier/splits.csv').set_index('split')
    whole_keys=set(zip(unit.record,unit.win))
    for split,g in allp.groupby('split'):
        old,new=g.native.eq(g.label),g.common_g.eq(g.label)
        values=dict(native_errors=int((~old).sum()),common_g_errors=int((~new).sum()),
                    corrected=int((~old&new).sum()),introduced=int((old&~new).sum()),
                    both_wrong=int((~old&~new).sum()),changed=int(g.native.ne(g.common_g).sum()))
        for name,value in values.items():
            assert value==archived_changes.at[split,name]
        if split=='official_pooled':
            continue
        test_keys=set(zip(g.record,g.win))
        assert len(test_keys)==len(g) and test_keys<=whole_keys
        train=unit.loc[[key not in test_keys for key in zip(unit.record,unit.win)]]
        values=dict(train_windows=len(train),test_windows=len(g),train_people=train.person.nunique(),
                    test_people=g.person.nunique(),train_records=train.record.nunique(),
                    test_records=g.record.nunique(),train_classes=train.label.nunique(),
                    test_classes=g.label.nunique(),sibling_in_train=int(g.record.isin(train.record).sum()))
        for name,value in values.items():
            assert value==archived_splits.at[split,name]
        assert np.array_equal(g.sibling_in_train,g.record.isin(train.record))

    projections, class_rows, comparisons, people = [], [], [], []
    for split in SPLITS:
        g = allp[allp.split.eq(split)].copy()
        for method in ['label', *METHODS]:
            g[method+'_activity'] = g[method].str.split('+').str[0].str.strip()
        for task, suffix, labs in [('joint15','',labels), ('activity6','_activity',sorted(unit.label.str.split('+').str[0].str.strip().unique()))]:
            truth = 'label'+suffix
            mats = {}
            persons = sorted(g.person.unique())
            weights = np.random.default_rng(20261202).multinomial(len(persons), np.ones(len(persons))/len(persons),size=5000)
            for method in METHODS:
                mat = cm(g[truth], g[method+suffix], labs)
                acc, f1 = stats(mat)
                projections.append(dict(split=split, task=task, method=method, n=len(g), accuracy=acc, macro_f1=f1))
                mats[method] = np.stack([cm(s[truth],s[method+suffix],labs) for _,s in g.groupby('person',sort=True)])
                for j,label in enumerate(labs):
                    tp, support, predicted = mat[j,j], mat[j].sum(),mat[:,j].sum()
                    class_rows.append(dict(split=split,task=task,method=method,label=label,support=support,
                                           correct=tp,predicted=predicted,recall=tp/support if support else 0,
                                           f1=2*tp/(support+predicted) if support+predicted else 0))
            pairs=[('common_g','native'),('common_g_acc_only','common_g'),
                   ('invariant_plus_context','common_g'),('context_only','common_g')]
            for new, base in pairs:
                delta = stats(mats[new].sum(0))-stats(mats[base].sum(0))
                boot = stats(np.einsum('bs,sjk->bjk',weights,mats[new]))-stats(np.einsum('bs,sjk->bjk',weights,mats[base]))
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                detail = []
                for person, s in g.groupby('person',sort=True):
                    old_correct=s[truth].eq(s[base+suffix]); new_correct=s[truth].eq(s[new+suffix])
                    d=int(new_correct.sum()-old_correct.sum())
                    detail.append(d)
                    people.append(dict(split=split,task=task,new=new,base=base,person=person,
                                       windows=len(s),corrected=int((new_correct&~old_correct).sum()),
                                       introduced=int((old_correct&~new_correct).sum()),net=d))
                detail=np.asarray(detail)
                comparisons.append(dict(split=split,task=task,new=new,base=base,delta_accuracy=delta[0],delta_macro_f1=delta[1],
                                        accuracy_low=lo[0],accuracy_high=hi[0],macro_f1_low=lo[1],macro_f1_high=hi[1],
                                        improved_people=int((detail>0).sum()),harmed_people=int((detail<0).sum()),tied_people=int((detail==0).sum())))
    pd.DataFrame(projections).to_csv(HERE/'projected_metrics.csv',index=False)
    pd.DataFrame(class_rows).to_csv(HERE/'class_metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(HERE/'paired_comparisons.csv',index=False)
    pd.DataFrame(people).to_csv(HERE/'person_changes.csv',index=False)

    seeds = pd.read_csv(SRC/'seed_sensitivity.csv')
    seed_summary=[]
    for split, g in seeds.groupby('split'):
        for metric in ['acc','macro_f1']:
            arr=g['delta_'+metric]
            seed_summary.append(dict(split=split, metric=metric, seeds=len(g),positive=int((arr>0).sum()),
                                     negative=int((arr<0).sum()),zero=int((arr==0).sum()),mean=arr.mean(),
                                     median=arr.median(),minimum=arr.min(),maximum=arr.max(),
                                     native_mean=g['native_'+metric].mean(),common_g_mean=g['common_g_'+metric].mean()))
    pd.DataFrame(seed_summary).to_csv(HERE/'seed_summary.csv',index=False)

    routing = pd.read_csv(SRC/'calibrated_people.csv')
    totals = pd.read_csv(SRC/'calibrated_transfer.csv').set_index(['target','method'])
    rt=[]
    for target, g in routing.groupby('target'):
        counts=g.pivot(index='person',columns='method',values='correct')
        n=g.drop_duplicates('person').set_index('person').windows.reindex(counts.index)
        keep=g.pivot(index='person',columns='method',values='kept_native')
        weights=np.random.default_rng(20261202).multinomial(len(n),np.ones(len(n))/len(n),size=5000)
        for method in counts:
            assert int(counts[method].sum()) == totals.at[(target,method),'correct']
            assert int(n.sum()) == totals.at[(target,method),'windows']
            assert int(keep[method].eq(target=='iphone').sum()) == totals.at[(target,method),'correct_unit_people']
            for base in ['keep_native','source_lookup','acc_tree']:
                diff=counts[method]-counts[base]
                samples=(weights@diff.to_numpy())/(weights@n.to_numpy())
                lo,hi=np.quantile(samples,[.025,.975])
                rt.append(dict(target=target,method=method,base=base,people=len(n),windows=int(n.sum()),
                               net_correct=int(diff.sum()),delta_accuracy=diff.sum()/n.sum(),
                               subject_equal_delta=(diff/n).mean(),accuracy_low=lo,accuracy_high=hi,
                               improved_people=int(diff.gt(0).sum()),harmed_people=int(diff.lt(0).sum()),
                               tied_people=int(diff.eq(0).sum()),changed_unit_people=int(keep[method].ne(keep[base]).sum())))
    pd.DataFrame(rt).to_csv(HERE/'routing_comparisons.csv',index=False)

    inputs=['classifier/predictions.csv','classifier/metrics.csv','classifier/record_support.csv',
            'classifier/paired_changes.csv','classifier/splits.csv',
            'seed_sensitivity.csv','calibrated_people.csv','calibrated_transfer.csv']
    validation=dict(source_commit='a0b7f45daa7b51e890f826b658fbafd2b90312f6',
                    archived_metric_rows=len(orig),maximum_metric_absolute_difference=max(errors),
                    archived_split_rows=len(archived_splits),archived_paired_change_rows=len(archived_changes),
                    unique_windows=len(unit),unique_recordings=int(unit.record.nunique()),unique_people=int(unit.person.nunique()),
                    bootstrap_draws=5000,bootstrap_seed=20261202,
                    input_sha256={f:hashlib.sha256((SRC/f).read_bytes()).hexdigest() for f in inputs})
    (HERE/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2))
    print(pd.DataFrame(comparisons).query("task == 'joint15' and split.str.startswith('to_')",engine='python').to_string(index=False))
    print(pd.DataFrame(rt).query("method == 'dual_tree'").to_string(index=False))


if __name__=='__main__':
    run()
