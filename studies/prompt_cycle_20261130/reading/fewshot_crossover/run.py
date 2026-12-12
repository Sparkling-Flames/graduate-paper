"""Paired three-person crossover, frozen unsupervised source features, sparse target labels."""
import importlib.util
import itertools
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
ROOT = CYCLE.parents[1]
sys.path.insert(0, str(CYCLE / 'experiment'))
from raw_exposure import get_views


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = read_module('exposure_pilot', CYCLE / 'argument/exposure_control/run.py')
generator = read_module('hapt_generator', ROOT / 'data/swav_source_09cb252/src/datasets/standardize_hapt.py')


def data():
    views = get_views()
    views['rec'] = views.record.str.extract(r'exp(\d+)').astype(int)
    hapt = views[views.view.eq('SwAV-HAPT')].reset_index(drop=True)
    source = views[views.view.eq('DAGHAR-UCI')].rename(columns={'label': 'activity'})
    keys = ['user', 'rec', 'activity', 'window', 'split']
    with ZipFile(pilot.DATA / 'DAGHAR_standardized_v2.zip') as z:
        tables = [pd.read_csv(z.open(f'standardized_view/UCI/{split}.csv')).assign(split=split)
                  for split in ['train', 'validation', 'test']]
    raw = pd.concat(tables, ignore_index=True)
    sx = pilot.features(raw[pilot.COLS].to_numpy().reshape(-1, 6, 60))
    raw = raw.rename(columns={'serial': 'rec', 'activity code': 'activity', 'standard activity code': 'label'})
    raw[['user','rec','activity','window','label']] = raw[['user','rec','activity','window','label']].astype(int)
    src = raw[keys + ['label']].merge(source[keys + ['frames']], on=keys, validate='one_to_one', sort=False)
    assert len(src) == len(source) == len(raw) and raw[keys].equals(src[keys])
    hx = np.empty((len(hapt), sx.shape[1]))
    with ZipFile(pilot.DATA / 'HAPT_source.zip') as z:
        bounds = np.loadtxt(z.open('RawData/labels.txt'), dtype=int)
        for (rec, user), group in hapt.groupby(['rec', 'user']):
            pairs = bounds[bounds[:, 0] == rec]
            frames = np.concatenate([np.arange(a - 1, b) for _, _, _, a, b in pairs])
            raw_signals = np.column_stack([np.loadtxt(z.open(f'RawData/{s}_exp{rec:02}_user{user:02}.txt'))
                                          for s in ['acc', 'gyro']])
            signal = raw_signals[frames]
            signal[:, :3] = generator._butter_highpass(signal[:, :3], fs=50)
            signal = generator._resample(signal, 50, 20)
            signal[:, :3] *= 9.80665
            count = len(signal) // 60
            assert count == len(group) and np.array_equal(group.window, np.arange(count))
            hx[group.index] = pilot.features(signal[:60 * count].reshape(count, 60, 6).transpose(0, 2, 1))
    assert src.user.nunique() == hapt.user.nunique() == 30
    return src, sx, hapt, hx


def fit_view(x):
    return make_pipeline(StandardScaler(), PCA(n_components=16, svd_solver='full')).fit(x)


def fold_data(src, hapt, test, donor, seed):
    six = test + donor
    common = src[~src.user.isin(six)]
    extra = src[src.user.isin(six)]
    quota = extra.groupby(['user', 'label']).size().unstack(fill_value=0).min()
    chosen = []
    for (user, label), group in extra.groupby(['user', 'label']):
        rng = np.random.default_rng([seed, user, label])
        chosen.extend(rng.choice(group.index, int(quota[label]), replace=False))
    extra = src.loc[chosen]
    arms = {name: pd.concat([common, extra[extra.user.isin(people)]]).sort_index()
            for name, people in [('exposed', test), ('isolated', donor)]}
    assert arms['exposed'].label.value_counts().sort_index().equals(arms['isolated'].label.value_counts().sort_index())
    assert all(group.user.nunique() == 27 for group in arms.values())
    train_ids = []
    for label, group in hapt[~hapt.user.isin(six)].groupby('label'):
        rng = np.random.default_rng([seed, min(six), label, 17])
        train_ids.append(rng.choice(group.index, 10, replace=False))
    return arms, np.array(train_ids)


def overlap(windows, test):
    frames = {rec: np.unique(np.concatenate(row.frames.to_list()))
              for rec, row in windows[windows.user.isin(test.user.unique())].groupby('rec')}
    return np.array([np.isin(row.frames, frames.get(row.rec, ())).sum() for row in test.itertuples()])


def main():
    src, sx, hapt, hx = data()
    rows, predictions, sources, labels = [], [], [], []
    groups = np.arange(1, 31).reshape(10, 3).tolist()
    for fold, people in enumerate(groups):
        donor = groups[fold ^ 1]
        test = hapt[hapt.user.isin(people)]
        for seed in range(271, 276):
            arms, train_ids = fold_data(src, hapt, people, donor, seed)
            transformed = {k: fit_view(sx[g.index]).transform(hx) for k, g in arms.items()}
            seen = {k: overlap(g, test) for k, g in arms.items()}
            assert not seen['isolated'].any() and seen['exposed'].any()
            for arm, s in arms.items():
                subset = s[s.user.isin(people + donor)][['user','rec','activity','window','split','label']].copy()
                sources.append(subset.assign(fold=fold, seed=seed, arm=arm))
            for budget in [5, 10]:
                train = hapt.loc[train_ids[:, :budget].ravel()]
                assert set(train.user).isdisjoint(people + donor) and len(train) == 7 * budget
                labels.append(train[['user','rec','window','label']].assign(fold=fold, seed=seed, budget=budget))
                transformed['target_pca'] = fit_view(hx[train.index]).transform(hx)
                transformed['target_direct'] = StandardScaler().fit(hx[train.index]).transform(hx)
                for arm, features in transformed.items():
                    clf = LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=seed)
                    clf.fit(features[train.index], train.label)
                    pred = clf.predict(features[test.index])
                    result = test[['user','rec','window','label']].assign(
                        prediction=pred, n_seen=seen.get(arm, np.zeros(len(test),dtype=int)),
                        fold=fold, seed=seed, budget=budget, arm=arm)
                    predictions.append(result)
                    for user, g in result.groupby('user'):
                        rows.append((fold, seed, budget, arm, user, len(g), (g.n_seen > 0).sum(),
                                     accuracy_score(g.label,g.prediction),
                                     f1_score(g.label,g.prediction,average='weighted',zero_division=0),
                                     f1_score(g.label,g.prediction,labels=range(7),average='macro',zero_division=0)))
    scores = pd.DataFrame(rows,columns=['fold','seed','budget','arm','user','n','overlap','accuracy','weighted_f1','macro_f1'])
    scores.to_csv(HERE/'scores.csv',index=False)
    pd.concat(predictions).to_csv(HERE/'predictions.csv.gz',index=False)
    pd.concat(sources).to_csv(HERE/'source_extras.csv.gz',index=False)
    pd.concat(labels).to_csv(HERE/'target_labels.csv.gz',index=False)
    scores.groupby(['budget','user','arm']).mean(numeric_only=True).to_csv(HERE/'person_scores.csv')
    print(scores.groupby(['budget','arm'])[['accuracy','weighted_f1','macro_f1']].mean().round(6))
    by_user = scores.groupby(['budget','fold','user','arm']).weighted_f1.mean().unstack()
    contrasts = []
    for budget, frame in by_user.groupby('budget'):
        for a, b in [('exposed','isolated'),('exposed','target_pca'),('isolated','target_pca'),
                     ('exposed','target_direct'),('isolated','target_direct')]:
            delta = frame[a] - frame[b]
            pairs = delta.groupby(frame.index.get_level_values('fold')//2).mean()
            signs = np.array(list(itertools.product([-1,1],repeat=len(pairs))))
            p = np.mean(np.abs((signs * pairs.to_numpy()).mean(1)) >= abs(pairs.mean()) - 1e-12)
            contrasts.append((budget,a,b,delta.mean(),(delta>0).sum(),p,*pairs))
    out = pd.DataFrame(contrasts,columns=['budget','arm','reference','mean_difference','people_positive',
                                          'pair_sign_p',*[f'pair_{i+1}' for i in range(5)]])
    out.to_csv(HERE/'contrasts.csv',index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
