"""Independent arithmetic/code audit of committed results; no data downloads or fitting.

Usage: python recompute_audit.py --repo /path/to/graduate-review --out /path/to/output
All oracle comparisons below are descriptive, post-hoc, and use the observed target
scores. They do not estimate prospective model-selection regret.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import scipy
from scipy.signal import resample_poly


def summarize_policy(scores, name, same_column, unit_column, seed_column):
    natural = scores.loc[scores['natural']]
    w = natural.pivot(index=seed_column, columns=[same_column, unit_column], values='macro_f1')
    shared, target = w[True], w[False]
    sg = 100 * (shared.common_g - shared.native)
    tg = 100 * (target.common_g - target.native)
    # idxmax tie order is irrelevant to regret if both encodings are identical.
    per_seed_choice = shared.idxmax(axis=1)
    selected_target = np.array([target.loc[s, c] for s, c in per_seed_choice.items()])
    fixed_choice = shared.mean().idxmax()
    fixed_target_best = target.mean().idxmax()
    return {
        'experiment': name,
        'seeds': len(w),
        'shared_native_f1_pct': 100 * shared.native.mean(),
        'shared_common_g_f1_pct': 100 * shared.common_g.mean(),
        'target_native_f1_pct': 100 * target.native.mean(),
        'target_common_g_f1_pct': 100 * target.common_g.mean(),
        'shared_gain_pp': sg.mean(),
        'target_gain_pp': tg.mean(),
        'gain_shift_pp': (tg - sg).mean(),
        'shared_mean_choice': fixed_choice,
        'target_mean_choice': fixed_target_best,
        'fixed_mean_choice_regret_pp': 100 * (target.mean().max() - target[fixed_choice].mean()),
        'target_g_positive_seeds': int((tg > 0).sum()),
        'shared_g_positive_seeds': int((sg > 0).sum()),
        'seedwise_oracle_regret_pp': 100 * np.mean(target.max(axis=1).to_numpy() - selected_target),
        'min_target_gain_pp': tg.min(),
        'max_target_gain_pp': tg.max(),
    }, pd.DataFrame({'shared_gain_pp': sg, 'target_gain_pp': tg})


def main(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    base = repo / 'studies/imu_next'
    sources = [
        'review_20261202/paired_scores.csv',
        'review_20261202/review.py',
        'learner_context_20261202/scores.csv',
        'learner_context_20261202/summary.csv',
        'audio_windows_20261202/scores.csv',
        'audio_windows_20261202/cells.csv',
        'audio_location_20261202/scores.csv',
        'audio_location_20261202/cells.csv',
        'exposure_curve_20261202/scores.csv',
        'exposure_curve_20261202/summary.csv',
    ]
    policies = []
    main_scores = pd.read_csv(base / sources[0])
    d = main_scores.loc[
        main_scores.split.isin(['sibling', 'other_record'])
        & main_scores.method.isin(['full_native', 'full_common_g'])
    ].copy()
    d['same'] = d.split.eq('sibling')
    d['unit'] = d.method.str.replace('full_', '', regex=False)
    d['natural'] = True
    summary, seeds = summarize_policy(d, 'extra8_original_20seeds', 'same', 'unit', 'seed')
    policies.append(summary)
    seeds.to_csv(out / 'main_seed_gains.csv')

    learner = pd.read_csv(base / 'learner_context_20261202/scores.csv')
    learner['natural'] = learner.same_acc.eq(learner.same_context)
    for model, d in learner.groupby('model'):
        summary, _ = summarize_policy(d, model, 'same_acc', 'unit', 'seed')
        policies.append(summary)
    pd.DataFrame(policies).to_csv(out / 'decision_summary.csv', index=False)

    audio = pd.read_csv(base / 'audio_windows_20261202/scores.csv')
    cells = audio.groupby(['recipe', 'rotation', 'condition', 'unit']).macro_f1.mean().unstack() * 100
    cells['gain_pp'] = cells.common_g - cells.native
    old = pd.read_csv(base / 'audio_windows_20261202/cells.csv').set_index(['recipe', 'rotation', 'condition'])
    assert np.allclose(cells[old.columns], old, atol=1e-10, rtol=0)
    cells.to_csv(out / 'audio_recipe_cells_verified.csv')
    audio_mean = cells.groupby(['recipe', 'condition']).mean()
    audio_mean.to_csv(out / 'audio_recipe_means.csv')
    effects = {
        'separate_aligned_common_g_new_record_minus_whole_pp':
            cells.loc[('separate', 0, 'other'), 'common_g'] - cells.loc[('whole', 0, 'other'), 'common_g'],
        'separate_aligned_common_g_same_minus_other_pp':
            cells.loc[('separate', 0, 'same'), 'common_g'] - cells.loc[('separate', 0, 'other'), 'common_g'],
        'separate_average_new_g_minus_repeat_pp':
            audio_mean.loc[('separate', 'other'), 'common_g'] - audio_mean.loc[('repeat', 'other'), 'common_g'],
        'separate_average_new_g_minus_whole_pp':
            audio_mean.loc[('separate', 'other'), 'common_g'] - audio_mean.loc[('whole', 'other'), 'common_g'],
    }

    location = pd.read_csv(base / 'audio_location_20261202/scores.csv')
    key = ['same_acc', 'same_audio', 'same_latitude']
    raw = location.pivot(index=key+['seed'], columns='unit', values='macro_f1')
    raw['gain_pp'] = 100 * (raw.common_g - raw.native)
    loc_means = raw.groupby(key).mean()
    loc_old = pd.read_csv(base / 'audio_location_20261202/cells.csv').set_index(key)
    assert np.allclose(loc_means['native'], loc_old.native_macro_f1, atol=1e-8, rtol=0)
    assert np.allclose(loc_means['common_g'], loc_old.common_g_macro_f1, atol=1e-8, rtol=0)
    assert np.allclose(loc_means.gain_pp, loc_old.gain_pp, atol=1e-8, rtol=0)
    loc_means.to_csv(out / 'modality_cells_verified.csv')

    exposure = pd.read_csv(base / 'exposure_curve_20261202/scores.csv')
    wide = exposure.pivot(index=['pairs_exposed', 'pair_seed', 'tree_seed'], columns='unit', values='macro_f1')
    wide['gain_pp'] = 100 * (wide.common_g - wide.native)
    totals = wide.groupby('pairs_exposed').mean()
    pair_orders = wide.groupby(['pairs_exposed', 'pair_seed']).gain_pp.mean()
    totals['allocation_min_gain_pp'] = pair_orders.groupby('pairs_exposed').min()
    totals['allocation_max_gain_pp'] = pair_orders.groupby('pairs_exposed').max()
    exp_old = pd.read_csv(base / 'exposure_curve_20261202/summary.csv').set_index('pairs_exposed')
    assert np.allclose(totals[['native', 'common_g']] * 100, exp_old[['native', 'common_g']], atol=1e-10, rtol=0)
    assert np.allclose(totals.gain_pp, exp_old.gain_pp, atol=1e-10, rtol=0)
    totals.to_csv(out / 'exposure_verified.csv')

    # Same numerical operator and partition as review.py, isolating one input sample.
    boundary_rows = []
    for source in [349, 351, 379, 399, 401, 419, 449, 451, 779, 799, 801]:
        x = np.zeros(1200)
        x[source] = 1
        z = resample_poly(x, 1, 5, padtype='line')
        indices = np.flatnonzero(np.abs(z) > 1e-12)
        windows = sorted(set((indices // 80).tolist()))
        boundary_rows.append(dict(input_index=source, input_seconds=source / 100,
                                  first_affected_output=int(indices.min()),
                                  last_affected_output=int(indices.max()),
                                  affected_windows=';'.join(map(str, windows)),
                                  affected_window_count=len(windows),
                                  window0_abs_weight=float(np.abs(z[:80]).sum()),
                                  window1_abs_weight=float(np.abs(z[80:160]).sum()),
                                  window2_abs_weight=float(np.abs(z[160:]).sum())))
    pd.DataFrame(boundary_rows).to_csv(out / 'resampling_support_probe.csv', index=False)

    metadata = dict(
        repository_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        scope='Committed result arithmetic and source-code audit; no raw-data retraining',
        oracle_warning='Post-hoc target-score oracle, not independent deployment regret',
        scipy_version=scipy.__version__,
        source_sha256={s: hashlib.sha256((base / s).read_bytes()).hexdigest() for s in sources},
        additional_effects_pp=effects,
    )
    (out / 'audit_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(pd.DataFrame(policies).to_string(index=False))
    print(json.dumps(effects, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.repo, args.out)
