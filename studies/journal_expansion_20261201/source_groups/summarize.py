"""Produce compact comparison tables and verify paired-record invariants."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main():
    checks={}
    initial=pd.read_csv(HERE/'summary.csv');later=pd.read_csv(HERE/'followup/summary.csv')
    keys=['dataset','scenario','method','point']
    matched=later.merge(initial,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    for col in initial.columns.difference(keys):
        assert np.allclose(matched[col+'_new'],matched[col+'_old'],equal_nan=True)
    checks['original_summary_rows_preserved']=len(matched)
    columns=['dataset','scenario','point','method','automatic_median','review_files_median','review_bundles_median',
             'wrong_median','wrong_min','wrong_max','si_wrong_median','g_wrong_median','low_wrong_median',
             'still_wrong_median','corrected_decisions_all_median','damaged_decisions_all_median']
    later.query("dataset=='HAR_PMD'")[columns].to_csv(HERE/'har_comparison.csv',index=False)
    later.query("scenario=='shared'")[columns].to_csv(HERE/'shared_comparison.csv',index=False)
    data=pd.read_csv(HERE/'followup/predictions_first_trial.csv.gz')
    sample=data[data.method=='record_A']
    pair=sample.groupby(['dataset','scenario','record']).agg(n=('world','size'),n_encoding=('encoding','nunique'),
                                                         n_group=('bundle','nunique'))
    assert (pair.n==2).all() and (pair.n_encoding==2).all() and (pair.n_group==1).all()
    assert data.wrong.eq(data.convert != data.encoding.eq('g')).all()
    joined=data.merge(data[data.method=='record_A'][['dataset','scenario','world','record','convert','wrong']],
                      on=['dataset','scenario','world','record'],suffixes=('','_base'),validate='many_to_one')
    assert joined.loc[joined.method=='low_motion_defer','wrong'].eq(joined.loc[joined.method=='low_motion_defer','wrong_base']).all()
    changed=joined.convert != joined.convert_base
    assert joined.loc[changed&joined.method.isin(['low_motion_borrow','guarded_low_borrow']),'low_motion'].all()
    checks.update(paired_real_record_scenarios_checked=len(pair),wrong_encoding_verified_rows=len(data),
                  defer_keeps_predictions=True,only_low_records_changed_by_borrowing=True)
    bundle=pd.read_csv(HERE/'followup/bundle_trials.csv.gz')
    k=['dataset','scenario','trial','point','method','bundle']
    paired=bundle.groupby(k)[['wrong','baseline_wrong','saved']].sum().reset_index()
    effects=paired.assign(benefit=paired.saved>0,harm=paired.saved<0,tie=paired.saved==0).groupby(k[:-1]).agg(
        bundles=('bundle','size'),benefit=('benefit','sum'),harm=('harm','sum'),tie=('tie','sum'),errors_saved=('saved','sum'))
    effects.to_csv(HERE/'bundle_effect_trials.csv')
    summary=effects.groupby(['dataset','scenario','point','method']).agg(['median','min','max'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary.reset_index().to_csv(HERE/'bundle_effect_summary.csv',index=False)
    # First preselected trial: actual changes by published activity and physical encoding.
    changed_rows=joined.assign(corrected=joined.wrong_base&~joined.wrong,damaged=~joined.wrong_base&joined.wrong)
    act=changed_rows.groupby(['dataset','scenario','method','activity','encoding']).agg(
        files=('record','size'),corrected=('corrected','sum'),damaged=('damaged','sum'))
    act.to_csv(HERE/'activity_changes_first_trial.csv')
    (HERE/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
