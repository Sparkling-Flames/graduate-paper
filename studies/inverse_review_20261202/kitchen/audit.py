"""Reproduce source results and compare untuned balanced, low-dimensional baselines.

Usage: python audit.py path/to/OPPORTUNITY.zip
Raw/derived signals remain in data/, while scores and predictions are saved here.
"""
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / 'studies/journal_discovery_20261202/action_objects'
sys.path.insert(0, str(SOURCE))
import reversal
import unpaired
import scarcity

reversal.HERE = HERE
unpaired.HERE = HERE
SIGNS = np.tile([1, 1, 1, -1, -1, -1], 2)
ACC = [0, 1, 2, 6, 7, 8]
GYRO = [3, 4, 5, 9, 10, 11]


def features(x, mode):
    if mode == 'phase':
        return x.reshape(len(x), -1)
    return np.column_stack([(x[:, -4:, ACC].mean(1) - x[:, :4, ACC].mean(1)),
                            x[:, :, GYRO].mean(1)])


def fit_predict(tx, ty, test, method, kind):
    if method == 'et':
        clf = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2, random_state=17, n_jobs=1)
    elif method == 'linear':
        clf = make_pipeline(StandardScaler(), LinearSVC(C=1, class_weight='balanced', random_state=17, max_iter=20000, dual='auto'))
    elif method == 'rbf':
        clf = make_pipeline(StandardScaler(), SVC(C=1, gamma='scale', class_weight='balanced'))
    else:
        raise ValueError(method)
    if len(np.unique(ty)) == 1:
        return np.repeat(ty[0], len(test))
    return clf.fit(features(tx, kind), ty).predict(features(test, kind))


def one_fold(person, fixture, p, r, obj, target, x):
    source = np.flatnonzero((p != person) & (obj == fixture) & (target == 0))
    test = np.flatnonzero((p == person) & (obj == fixture))
    if not len(test):
        return []
    assert np.all(target[source + 1] == 1)
    results = []
    for seed in [17, 29, 43]:
        order = scarcity.schedule(p, r, source, seed)
        for budget, n in [('zero', 0), ('one', 1), ('two', 2), ('half', len(source) // 2)]:
            selected = source + np.isin(source, order[:n])
            tx, ty = x[selected], target[selected]
            for method, kind, aug in [('et', 'phase', 'real'), ('et', 'phase', 'physical'),
                                      ('linear', 'phase', 'real'), ('linear', 'phase', 'physical'),
                                      ('rbf', 'phase', 'real'),
                                      ('linear', 'direction', 'real'), ('linear', 'direction', 'physical'),
                                      ('rbf', 'direction', 'real')]:
                if aug == 'physical':
                    train, labels = np.concatenate([tx, tx[:, ::-1] * SIGNS]), np.r_[ty, 1 - ty]
                else:
                    train, labels = tx, ty
                pred = fit_predict(train, labels, x[test], method, kind)
                for k, yhat in zip(test, pred):
                    results.append((person, fixture, seed, budget, method, kind, aug,
                                    len(ty), n, int(k), r[k], int(target[k]), int(yhat)))
    return results


def main(path):
    with ZipFile(path) as z:
        dictionary = z.read('OpportunityUCIDataset/dataset/column_names.txt').decode('latin1')
        for site, start in [('RLA', 64), ('LLA', 90)]:
            for j, ch in enumerate(['accX', 'accY', 'accZ', 'gyroX', 'gyroY', 'gyroZ']):
                assert f'Column: {start+j} InertialMeasurementUnit {site} {ch};' in dictionary
        assert 'Column: 250 ML_Both_Arms' in dictionary
        (HERE / 'field_verification.txt').write_text('\n'.join(l for l in dictionary.splitlines() if any(l.startswith(f'Column: {c} ') for c in [1,250,*reversal.ARMS]))+'\n')
    p, r, obj, target, full_x = map(np.array, zip(*reversal.extract(path)))
    x = full_x[:, :, :12]
    assert len(x) == 802 and (target == 0).sum() == 401
    np.testing.assert_allclose(features(x[:, ::-1] * SIGNS, 'direction'), -features(x, 'direction'), atol=1e-10)
    np.savez_compressed(path.parent/'paired_phase_cache.npz', p=p, r=r, obj=obj, y=target, x=x)
    metadata = dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), archive_bytes=path.stat().st_size,
                    source_commit='7f04fca', events=len(x), people={u:int(sum(p==u)) for u in np.unique(p)},
                    fixtures={u:int(sum(obj==u)) for u in np.unique(obj)})
    (HERE/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')

    # Exact repeat on a fresh download, with outputs redirected away from original study.
    unpaired.run(path)
    reproduced = pd.read_csv(HERE/'unpaired_source.csv')
    published = pd.read_csv(SOURCE/'unpaired_source.csv')
    pd.testing.assert_frame_equal(reproduced, published)
    print('Unpaired published rows reproduced exactly.', flush=True)

    parts = Parallel(n_jobs=4)(delayed(one_fold)(u, f, p, r, obj, target, x)
                               for u in np.unique(p) for f in np.unique(obj))
    cols = ['person', 'fixture', 'seed', 'budget', 'model', 'features', 'augmentation',
            'real_labels', 'real_close', 'event_id', 'run', 'truth', 'prediction']
    d = pd.DataFrame([row for part in parts for row in part], columns=cols)
    d['correct'] = (d.truth == d.prediction).astype(int)
    d.to_csv(HERE/'predictions.csv.gz', index=False, compression='gzip')
    keys = ['person', 'fixture', 'seed', 'budget', 'model', 'features', 'augmentation', 'truth']
    folds = d.groupby(keys, as_index=False).agg(n=('correct','size'), correct=('correct','sum'))
    folds.to_csv(HERE/'folds.csv', index=False)
    totals = folds.groupby(['seed','budget','model','features','augmentation','truth']).correct.sum().unstack()
    totals.columns = ['open_correct','close_correct']
    totals['total_correct'] = totals.sum(axis=1)
    totals.to_csv(HERE/'totals.csv')

    # Match original ExtraTrees fixed-label allocations exactly.
    orig = pd.read_csv(SOURCE/'scarcity_totals.csv')
    ours = totals.reset_index()
    for mode in ['real','physical']:
        a = orig[orig['mode']==mode].set_index(['start','budget']).sort_index()
        b = ours[(ours.model=='et') & (ours.augmentation==mode)].set_index(['seed','budget']).sort_index()
        np.testing.assert_array_equal(a[['open_correct','close_correct','total_correct']], b[['open_correct','close_correct','total_correct']])
    print('Fixed-budget ExtraTrees rows reproduced exactly.', flush=True)
    print(totals.groupby(['budget','model','features','augmentation']).agg(['min','max']).to_string())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]).resolve())
