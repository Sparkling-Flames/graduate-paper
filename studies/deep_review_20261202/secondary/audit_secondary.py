"""Independent checks of saved predictions only; never modifies the source repo."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
S = ROOT / 'studies'
CROSS = S / 'inverse_review_20261202/crosscheck'
BRAIN = S / 'cross_study_brainstorm_20261202'


def cycles():
    people = pd.read_csv(BRAIN/'cycles_people.csv')
    activity = pd.read_csv(BRAIN/'cycles_activity.csv')
    summary = []
    for offset, group in people.groupby('offset'):
        summary.append(dict(offset=offset, windows=group.windows.sum(), people=len(group),
                            event_weighted=np.average(group.true_wins, weights=group.windows),
                            person_equal=group.true_wins.mean(),
                            person_min=group.true_wins.min(), person_max=group.true_wins.max()))
    result = pd.DataFrame(summary)
    result.to_csv(OUT/'cycles_recomputed.csv', index=False)
    pivot = people.pivot(index='person',columns='offset',values='true_wins')
    pivot['half_minus_whole'] = pivot.half - pivot.one
    pivot['onehalf_minus_whole'] = pivot.one_and_half - pivot.one
    pivot.to_csv(OUT/'cycles_subject_contrasts.csv')
    activity[['activity','offset','true_wins','windows','people','period_s']].to_csv(OUT/'cycles_by_activity.csv',index=False)
    return result.to_dict('records')


def donors():
    cmu = pd.read_csv(CROSS/'cmu_all_pairs_predictions.csv.gz')
    cmu['allocation'] = cmu.donor_one + '/' + cmu.donor_two
    cmu['corpus'] = 'CMU-MMAC'
    opp = pd.read_csv(CROSS/'kitchen_predictions.csv.gz').query("design=='matched_people'").copy()
    opp['corpus'] = 'OPPORTUNITY'
    methods = ['real_gyromean6','tree_physical']
    all_data = pd.concat([cmu,opp],ignore_index=True).query('method in @methods')
    assert (all_data.correct == (all_data.prediction == all_data.truth)).all()
    event = all_data.groupby(['corpus','fixture','method','person','event_id']).agg(
        true_label=('truth','first'),predicted_one=('prediction','sum'),
        allocation_count=('prediction','size'),accuracy=('correct','mean')).reset_index()
    n,k = event.allocation_count,event.predicted_one
    event['distinct_pair_flip'] = 2*k*(n-k)/(n*(n-1))
    event['invariant'] = k.eq(0) | k.eq(n)
    event['invariant_correct'] = event.accuracy.eq(1)
    event['invariant_wrong'] = event.accuracy.eq(0)
    event.to_csv(OUT/'donor_events_recomputed.csv', index=False)
    summaries = []
    for keys, group in event.groupby(['corpus','fixture','method']):
        summaries.append(dict(zip(['corpus','fixture','method'],keys)) | dict(
            real_events=len(group),people=group.person.nunique(),
            accuracy_events=group.accuracy.mean(),
            accuracy_people=group.groupby('person').accuracy.mean().mean(),
            prediction_flip=group.distinct_pair_flip.mean(),
            invariant_events=int(group.invariant.sum()),
            invariant_correct=int(group.invariant_correct.sum()),
            invariant_wrong=int(group.invariant_wrong.sum()),
            events_majority_correct=int(group.accuracy.gt(.5).sum()),
            allocations_min=int(group.allocation_count.min()),allocations_max=int(group.allocation_count.max())))
    summaries = pd.DataFrame(summaries)
    summaries.to_csv(OUT/'donor_summary_recomputed.csv',index=False)

    # Verify published donor flip calculation exactly, then re-evaluate method selection
    # using saved calibration hits. Selection is within training donors, not test labels.
    old = pd.read_csv(BRAIN/'donor_sensitivity.csv').rename(columns={'dataset':'corpus','object':'fixture'})
    # In the checked-in table, the dataset labels are OPPORTUNITY / CMU-MMAC.
    check = summaries.merge(old,on=['corpus','fixture','method'],validate='one_to_one')
    assert len(check)==len(summaries)
    np.testing.assert_allclose(check.prediction_flip,check.different_calibration_pair_flip,rtol=0,atol=1e-14)
    cal = pd.read_csv(CROSS/'selection_calibration.csv')
    cal_cmu = cal.query("corpus=='CMU-MMAC'")
    test = cmu[cmu.method.isin(methods)].pivot(index=['fixture','donor_one','donor_two','person','event_id'],columns='method',values='correct').reset_index()
    test = test.merge(cal_cmu,on=['fixture','donor_one','donor_two'],validate='many_to_one')
    adv = test.tree_calibration_hits - test.proto_calibration_hits
    test['choose_tie_proto'] = np.where(adv.gt(0),test.tree_physical,test.real_gyromean6)
    test['choose_tie_tree'] = np.where(adv.ge(0),test.tree_physical,test.real_gyromean6)
    cols = methods+['choose_tie_proto','choose_tie_tree']
    per_event = test.groupby(['fixture','person','event_id'])[cols].mean().reset_index()
    selected = per_event.groupby('fixture')[cols].mean()
    published = pd.read_csv(CROSS/'selection_results.csv').query("corpus=='CMU-MMAC'").set_index('fixture')
    np.testing.assert_allclose(selected[cols],published.loc[selected.index,cols],rtol=0,atol=1e-14)
    selected.to_csv(OUT/'cmu_selection_verified.csv')
    choice_counts = cal.groupby(['corpus','fixture','choice']).size().unstack(fill_value=0)
    choice_counts.to_csv(OUT/'selection_choice_counts.csv')
    return summaries.query("corpus=='CMU-MMAC'").to_dict('records')


def stairs():
    pred = pd.read_csv(S/'journal_discovery_20261202/paired_devices/predictions.csv.gz')
    bouts = pd.read_csv(S/'journal_discovery_20261202/stair_recovery/stair_bouts.csv').query('duration>=20').sort_values(['subject','start'])
    rows = []
    for subject, group in bouts.groupby('subject'):
        if tuple(group.activity) != (12,13,12,13):
            continue
        person = int(subject.removeprefix('subject'))
        for bout_idx,bout in enumerate(group.itertuples(),1):
            windows = pred[(pred.person.eq(person)) & (pred.activity.eq(bout.activity)) & (pred.time.ge(bout.start-1e-7)) & (pred.time.add(4).le(bout.end+1e-7))].sort_values('time')
            for order,win in enumerate(windows.itertuples(),1):
                rows.append(dict(person=person,bout_index=bout_idx,activity=bout.activity,order=order,
                                 relative_start=win.time-bout.start,remaining=bout.end-win.time-4,
                                 prediction=win.fused,correct=int(win.fused==bout.activity),
                                 wrist=win.wrist,ankle=win.ankle,ankle_correct=int(win.ankle==bout.activity)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'stairs_windows_recomputed.csv',index=False)
    summary = df.groupby('order').agg(correct=('correct','sum'),ankle_correct=('ankle_correct','sum'),windows=('correct','size'),people=('person','nunique'))
    summary['accuracy'] = summary.correct / summary.windows
    summary.to_csv(OUT/'stairs_by_ordinal_window.csv')
    first = df[df.order.eq(1)]
    assert len(first)==28
    first_long = first.melt(id_vars=['person','activity'],value_vars=['prediction','ankle'],var_name='model',value_name='predicted_class')
    first_counts = first_long.groupby(['model','activity','predicted_class']).size().rename('count').reset_index()
    first_counts.to_csv(OUT/'stairs_first_window_confusions.csv',index=False)
    interior = df[df.relative_start.ge(10) & df.remaining.ge(10)]
    int_summary = interior.groupby('activity').agg(fused_correct=('correct','sum'),ankle_correct=('ankle_correct','sum'),windows=('correct','size'))
    int_summary.to_csv(OUT/'stairs_interior_10s.csv')
    return {'first_window_counts':first_counts.to_dict('records'),
            'by_order':summary.head(5).reset_index().to_dict('records'),
            'interior10':int_summary.reset_index().to_dict('records')}


def main():
    report = {'repo':str(ROOT),'commit':'5fb32c4f0a755146ff0dedc12738dcefa375ed22',
              'cycles':cycles(),'donors':donors(),'stairs':stairs(),
              'limits':'Saved predictions only. No raw-signal extraction, model refit, new cohort, or confirmatory independent test.'}
    (OUT/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
