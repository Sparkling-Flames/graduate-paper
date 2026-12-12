"""Independent scoring and post-hoc diagnostics of archived predictions; no fitting."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / 'evidence/studies'

def score(y, predictions, classes):
    return np.array([100 * f1_score(y, p, labels=classes, average='macro', zero_division=0)
                     for p in predictions])

def route(pred, folds, choices):
    out = np.empty_like(pred[0])
    for f, choice in zip(sorted(np.unique(folds)), choices):
        mask = folds == f
        out[:, mask] = pred[choice][:, mask]
    return out

def finite_policy_oracle(y, pred, folds, classes, mode_names):
    """Hindsight-only maximum of the exact pooled mean-of-seed-macro-F1 estimand."""
    rows = []
    for choices in itertools.product(range(len(mode_names)), repeat=len(np.unique(folds))):
        scores = score(y, route(pred, folds, choices), classes)
        rows.append({'choices': [mode_names[i] for i in choices], 'macro_f1_pct': float(scores.mean())})
    return sorted(rows, key=lambda r: r['macro_f1_pct'], reverse=True)

def audit_opportunity():
    d = EVIDENCE / 'opportunity_rank_20261203'
    index = pd.read_csv(d / 'window_index.csv')
    assign = pd.read_csv(d / 'assignment.csv.gz')
    choices = pd.read_csv(d / 'inner_choices.csv')
    original = pd.read_csv(d / 'outer_scores.csv').set_index('group')
    inner = np.load(d / 'inner_predictions.npz')['pred']
    outer = np.load(d / 'outer_predictions.npz')['pred']
    labels = np.array([1, 2, 4, 5])
    y = index.label.to_numpy()
    assert not index.duplicated(['person', 'run', 'first_row']).any()
    assert (index.last_row - index.first_row == 14).all()
    assert not assign.duplicated(['outer', 'target']).any()
    for key in ['target', 'same_anchor', 'other_anchor']:
        selected = index.iloc[assign[key]]
        np.testing.assert_array_equal(selected[['person', 'label']].values,
                                      assign[['person', 'label']].values)
        expected_run = assign.other if key == 'other_anchor' else assign.current
        np.testing.assert_array_equal(selected.run, expected_run)
        assert np.all(selected.run.values != assign.outer.values)
    np.testing.assert_array_equal(index.iloc[assign.target].first_row.values,
                                  index.iloc[assign.same_anchor].last_row.values + 1)
    inner_error = 0.0
    inflation_rows = []
    for fold, group in assign.groupby('outer'):
        arm_scores = {}
        for side, side_name in enumerate(['same', 'other']):
            saved = choices[(choices.fold == fold) & (choices.validation == side_name)].iloc[0]
            vals = [score(group.label.values, inner[side, m][:, group.index], labels).mean()
                    for m in range(2)]
            inner_error = max(inner_error, max(abs(vals - saved[['published', 'rms']].to_numpy(float))))
            pick = int(vals[1] > vals[0] + 1e-10)
            assert saved['first'] == ['published', 'rms'][pick]
            mask = index.run.values == fold
            np.testing.assert_array_equal(outer[2 + side][:, mask], outer[pick][:, mask])
            arm_scores[side_name] = vals
        inflation_rows.append({'fold': int(fold),
            'published_same_minus_other_pp': float(arm_scores['same'][0] - arm_scores['other'][0]),
            'rms_same_minus_other_pp': float(arm_scores['same'][1] - arm_scores['other'][1]),
            'change_in_rms_advantage_pp': float((arm_scores['same'][1] - arm_scores['same'][0])
                                                 - (arm_scores['other'][1] - arm_scores['other'][0]))})
    groups = [('all', index.index), ('p1_to_3', index.index[index.person < 4])]
    groups += [(f'fold_{k}', g.index) for k, g in index.groupby('run')]
    groups += [(f'person_{k}', g.index) for k, g in index.groupby('person')]
    groups += [(f'person_{p}_fold_{f}', g.index) for (p, f), g in index.groupby(['person', 'run'])]
    outer_error = 0.0
    group_rows = []
    for name, ids in groups:
        vals = [score(y[ids], outer[m][:, ids], labels) for m in range(4)]
        means = np.array([v.mean() for v in vals])
        outer_error = max(outer_error, float(np.max(abs(means - original.loc[name,
                          ['published', 'rms', 'select_same', 'select_other']].to_numpy(float)))))
        gains = vals[1] - vals[0]
        group_rows.append({'group': name, 'targets': len(ids), 'published': float(means[0]),
            'rms': float(means[1]), 'rms_minus_published_pp': float(gains.mean()),
            'rms_winning_seeds': int((gains > 1e-10).sum()),
            'published_winning_seeds': int((gains < -1e-10).sum())})
    np.testing.assert_array_equal(outer[2], outer[3])
    np.testing.assert_array_equal(outer[2], outer[1])
    assert inner_error < 1e-9 and outer_error < 1e-9
    oracles = finite_policy_oracle(y, outer[:2], index.run.values, labels, ['published', 'rms'])
    return {'verification': {'windows': len(index), 'inner_targets_counting_reuse': len(assign),
                'max_inner_error_pp': inner_error, 'max_outer_error_pp': outer_error,
                'equal_policy_predictions': True, 'no_fit_performed': True,
                'raw_signal_and_feature_reconstruction_performed': False},
            'validation_inflation': inflation_rows, 'groups': group_rows,
            'posthoc_pooled_oracle': oracles[0], 'all_posthoc_policies': oracles}

def audit_extrasensory():
    d = EVIDENCE / 'imu_next/outer_record_choice_20261203'
    z = np.load(d / 'outer_predictions.npz')
    pred = z['predictions']; y = z['truth']; labels = np.arange(len(z['label_names']))
    index = pd.read_csv(d / 'test_index.csv')
    np.testing.assert_array_equal(index.class_id.values, y)
    np.testing.assert_array_equal(index.person.values, z['person'])
    folds = index.outer_fold.values
    names = ['native', 'common_g', 'rms', 'select_same', 'select_other']
    totals = {name: float(score(y, pred[m], labels).mean()) for m, name in enumerate(names)}
    np.testing.assert_array_equal(route(pred[:3], folds, [0, 0, 0]), pred[3])
    np.testing.assert_array_equal(route(pred[:3], folds, [2, 1, 1]), pred[4])
    oracles = finite_policy_oracle(y, pred[:3], folds, labels, names[:3])
    oracle = oracles[0]['macro_f1_pct']
    fixed_best = max(totals[n] for n in names[:3])
    return {'windows': len(index), 'people': int(index.person.nunique()),
            'recordings': int(index.record.nunique()), 'pooled_scores': totals,
            'posthoc_pooled_oracle': oracles[0], 'all_posthoc_policies': oracles,
            'finite_fold_policy_regret_pp': {n: oracle - totals[n] for n in names},
            'best_fixed_candidate_score': fixed_best,
            'select_other_minus_select_same_pp': totals['select_other'] - totals['select_same'],
            'select_other_minus_fixed_g_pp': totals['select_other'] - totals['common_g'],
            'no_fit_performed': True}

if __name__ == '__main__':
    result = {'source_commit': '67b5cb07cbeff96f22bf86f3a0432c2376e25ce5',
              'scope': 'Archived prediction rescoring and exploratory post-hoc diagnostics only.',
              'opportunity': audit_opportunity(), 'extrasensory': audit_extrasensory()}
    (BASE / 'saved_prediction_audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({'opportunity_verification': result['opportunity']['verification'],
        'opportunity_oracle': result['opportunity']['posthoc_pooled_oracle'],
        'opportunity_negative_person_folds': [r for r in result['opportunity']['groups']
            if 'person_' in r['group'] and '_fold_' in r['group'] and r['rms_minus_published_pp'] < 0],
        'extrasensory': {k:v for k,v in result['extrasensory'].items() if k != 'all_posthoc_policies'}},
        indent=2, ensure_ascii=False))
