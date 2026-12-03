"""Independent routing, support and sklearn scoring checks; export the fold comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
MODES = ['published','rms']


def mean_f1(truth, pred):
    return 100*np.mean([f1_score(truth,p,labels=[1,2,4,5],average='macro',
                                 zero_division=0) for p in pred])


def main():
    index=pd.read_csv(HERE/'window_index.csv')
    a=pd.read_csv(HERE/'assignment.csv.gz')
    choices=pd.read_csv(HERE/'inner_choices.csv')
    summary=pd.read_csv(HERE/'outer_scores.csv').set_index('group')
    inner=np.load(HERE/'inner_predictions.npz')['pred']
    outer=np.load(HERE/'outer_predictions.npz')['pred']
    assert index.shape[0]==len(index.drop_duplicates(['person','run','first_row']))
    np.testing.assert_array_equal(index.last_row-index.first_row,14)
    for key in ['target','same_anchor','other_anchor']:
        rr=index.iloc[a[key]]
        np.testing.assert_array_equal(rr[['person','label']].values,a[['person','label']].values)
        np.testing.assert_array_equal(rr.run,a.other if key=='other_anchor' else a.current)
        assert (rr.run.values!=a.outer.values).all()
    assert (a.current!=a.other).all()
    assert (index.loc[a.target,'first_row'].to_numpy()==
            index.loc[a.same_anchor,'last_row'].to_numpy()+1).all()
    assert not a.duplicated(['outer','target']).any()
    cache=np.load(HERE/'window_features.npz')
    src=cache['source_limits']
    share=(src[a.target,0]>=0)&(src[a.target,0]==src[a.same_anchor,1])
    np.testing.assert_array_equal(share.sum(1),a.shared_fields)
    np.testing.assert_array_equal((cache['features'][a.same_anchor,6:]!=
                                 cache['features'][a.other_anchor,6:]).any(1),a.swap_changes_vector)
    fold_rows=[]
    for fold,g in a.groupby('outer'):
        test=index.index[index.run==fold]
        row={'fold':fold,'outer_windows':len(test)}
        actual=summary.loc[f'fold_{fold}']
        row['outer_first']=actual.outer_first
        for s,name in enumerate(['same','other']):
            line=choices[(choices.fold==fold)&(choices.validation==name)].iloc[0]
            for m,mode in enumerate(MODES):
                val=mean_f1(g.label,inner[s,m][:,g.index])
                np.testing.assert_allclose(val,line[mode],rtol=0,atol=1e-8)
            route=int(line.rms>line.published+1e-10)
            np.testing.assert_array_equal(outer[2+s][:,test],outer[route][:,test])
            row[f'{name}_first']=line['first']
            row[f'{name}_inner_rms_minus_pub']=line.rms-line.published
        for m,mode in enumerate(MODES):
            val=mean_f1(index.label[test],outer[m][:,test])
            np.testing.assert_allclose(val,actual[mode],rtol=0,atol=1e-8)
            row[f'outer_{mode}']=val
        row['select_same']=actual.select_same
        row['select_other']=actual.select_other
        fold_rows.append(row)
    for group,rows in [('all',index.index),('p1_to_3',index.index[index.person<4]),
                       *[(f'person_{p}',g.index) for p,g in index.groupby('person')]]:
        for m,mode in enumerate([*MODES,'select_same','select_other']):
            np.testing.assert_allclose(mean_f1(index.label[rows],outer[m][:,rows]),
                                       summary.loc[group,mode],rtol=0,atol=1e-8)
    pd.DataFrame(fold_rows).to_csv(HERE/'rank_table.csv',index=False)
    print('Passed: source exposure, identical targets and labels, isolated runs, '
          'all inner decisions, outer prediction routing and macro F1.')


if __name__=='__main__':
    main()
