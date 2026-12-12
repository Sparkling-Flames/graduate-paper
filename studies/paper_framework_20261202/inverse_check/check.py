"""Exploratory four-label OPPORTUNITY fridge check; see protocol.md.

When archived at studies/paper_framework_20261202/inverse_check, defaults
resolve the repository and its ignored paired-phase cache automatically.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main(root, cache, out):
    out.mkdir(parents=True, exist_ok=True)
    au = module('opportunity_audit', root / 'studies/inverse_review_20261202/kitchen/audit.py')
    cm = module('cmu_eval', root / 'studies/inverse_review_20261202/cmu/evaluate.py')
    with np.load(cache) as data:
        p, r, obj, y, x = (data[k] for k in ['p', 'r', 'obj', 'y', 'x'])
    rows, choices = [], []
    with threadpool_limits(limits=1):
        for held in np.unique(p):
            source = np.flatnonzero((p != held) & (obj == 'fridge') & (y == 0))
            test = np.flatnonzero((p == held) & (obj == 'fridge'))
            assert np.all(y[source + 1] == 1)
            assert np.array_equal(p[source], p[source + 1])
            assert np.array_equal(r[source], r[source + 1])
            assert np.array_equal(obj[source], obj[source + 1])
            for seed in [17, 29, 43]:
                order = au.scarcity.schedule(p, r, source, seed)
                old = order[:4].copy()
                old[:2] += 1
                matched = np.array([i for k in order[:2] for i in [k, k + 1]])
                people = np.random.default_rng(seed).permutation(np.unique(p[source]))[:2]
                cmfirst = np.array([
                    np.flatnonzero((p == u) & (obj == 'fridge') & (y == k))[0]
                    for u in people for k in [0, 1]
                ])
                allocations = [
                    ('original_B4', old),
                    ('paired_people_schedule', matched),
                    ('cmu_people_first', cmfirst),
                ]
                for policy, sel in allocations:
                    tx, ty = x[sel], y[sel]
                    assert len(sel) == 4 and len(np.unique(sel)) == 4
                    assert ty.sum() == 2 and held not in set(p[sel])
                    if policy != 'original_B4':
                        assert len(set(p[sel])) == 2
                        assert all(set(ty[p[sel] == u]) == {0, 1} for u in set(p[sel]))
                    choices.append(dict(
                        policy=policy, held=held, seed=seed,
                        selected=';'.join(map(str, sel)), people=';'.join(p[sel]),
                        runs=';'.join(r[sel]), labels=';'.join(map(str, ty)),
                    ))
                    # All methods receive the very same four real events.
                    methods = [
                        'tree_real', 'tree_plain', 'tree_physical', 'linear_real',
                        'prototype_real_phase', 'prototype_real_gyromean6',
                    ]
                    for method in methods:
                        if method.startswith('tree'):
                            if method == 'tree_real':
                                bank, labels = tx, ty
                            else:
                                signs = au.SIGNS if method == 'tree_physical' else 1.
                                bank = np.concatenate([tx, tx[:, ::-1] * signs])
                                labels = np.r_[ty, 1 - ty]
                            pred = cm.et_predict(bank, labels, x[test])
                        elif method == 'linear_real':
                            pred = cm.linear_predict(tx, ty, x[test])
                        else:
                            pred = cm.proto_predict(tx, ty, x[test], method.removeprefix('prototype_real_'))
                        for i, yp in zip(test, pred):
                            rows.append(dict(
                                policy=policy, held=held, seed=seed, method=method,
                                event_id=int(i), truth=int(y[i]), prediction=int(yp),
                                correct=int(yp == y[i]),
                            ))
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(choices).to_csv(out / 'label_selections.csv', index=False)
    totals = predictions.groupby(['policy', 'seed', 'method'], as_index=False).agg(
        n=('correct', 'size'), correct=('correct', 'sum'))
    totals.to_csv(out / 'totals.csv', index=False)
    folds = predictions.groupby(['policy', 'seed', 'method', 'held'], as_index=False).agg(
        n=('correct', 'size'), correct=('correct', 'sum'))
    folds.to_csv(out / 'folds.csv', index=False)
    assert totals.n.eq(256).all()
    assert not predictions.duplicated(['policy', 'seed', 'method', 'event_id']).any()
    provenance = {
        'cache_sha256': hashlib.sha256(cache.read_bytes()).hexdigest(),
        'input_events': len(x),
        'fridge_events': int((obj == 'fridge').sum()),
        'people': sorted(np.unique(p).tolist()),
        'seeds': [17, 29, 43],
        'real_labels_per_configuration': 4,
        'output_sha256': {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in ['predictions.csv', 'label_selections.csv', 'totals.csv', 'folds.csv']
        },
    }
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(totals.to_string(index=False))
    print('Per-person differences, physical tree minus real gyro prototype:')
    pivot = folds.pivot(index=['policy', 'seed', 'held'], columns='method', values='correct')
    print((pivot.tree_physical - pivot.prototype_real_gyromean6).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--cache', type=Path,
                        help='Default: REPO_ROOT/data/inverse_review_20261202/opportunity/paired_phase_cache.npz')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    cache = (args.cache or repo_root / 'data/inverse_review_20261202/opportunity/paired_phase_cache.npz').resolve()
    main(repo_root, cache, args.output.resolve())
