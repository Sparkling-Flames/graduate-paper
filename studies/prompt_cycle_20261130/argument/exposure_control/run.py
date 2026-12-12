"""Matched source-person exposure with an unlabeled frozen PCA and seven-class HAPT probe."""
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import importlib.util

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CYCLE = HERE.parents[1]
ROOT = CYCLE.parents[1]
DATA = ROOT / 'data'
AXES = [f'{sensor}-{axis}' for sensor in ('accel', 'gyro') for axis in 'xyz']
COLS = [f'{axis}-{i}' for axis in AXES for i in range(60)]
TARGET = (28, 29, 30)
DONORS = (22, 23, 25, 26)


def features(signal):
    acc = np.linalg.norm(signal[:, :3], axis=1)
    gyro = np.linalg.norm(signal[:, 3:], axis=1)
    x = np.concatenate([signal, acc[:, None], gyro[:, None]], axis=1)
    center = x - x.mean(2, keepdims=True)
    power = np.abs(np.fft.rfft(center * np.hanning(60), axis=2)) ** 2
    hz = np.fft.rfftfreq(60, d=0.05)
    blocks = [x.mean(2), x.std(2), np.ptp(x, axis=2), np.abs(np.diff(x, axis=2)).mean(2)]
    for lo, hi in [(0, 1), (1, 3), (3, 6), (6, 10)]:
        mask = (hz >= lo) & ((hz <= hi) if hi == 10 else (hz < hi))
        blocks.append(np.log1p(power[:, :, mask].sum(2)))
    return np.concatenate(blocks, axis=1)


def hapt(return_signal=False):
    # Read and execute the exact public generator helpers, without installing its package.
    script = 'src/datasets/standardize_hapt.py'
    with ZipFile(DATA / 'SwAV_HAR_public.zip') as archive:
        name = next(n for n in archive.namelist() if n.endswith('/' + script))
        module = importlib.util.module_from_spec(importlib.util.spec_from_loader('author_hapt', loader=None))
        exec(compile(archive.read(name), name, 'exec'), module.__dict__)
    meta, arrays, frame_ids = [], [], []
    with ZipFile(DATA / 'HAPT_source.zip') as archive:
        bounds = np.loadtxt(archive.open('RawData/labels.txt'), dtype=int)
        for rec, user in np.unique(bounds[:, :2], axis=0):
            if 22 <= user <= 27:
                continue
            group = bounds[bounds[:, 0] == rec]
            signal = np.column_stack([np.loadtxt(archive.open(f'RawData/{s}_exp{rec:02}_user{user:02}.txt')) for s in ('acc', 'gyro')])
            ix = np.concatenate([np.arange(a-1, b) for _, _, _, a, b in group])
            y = np.concatenate([np.full(b-a+1, module.ACTIVITY_MAP[act]) for _, _, act, a, b in group])
            signal = signal[ix]
            signal[:, :3] = module._butter_highpass(signal[:, :3], fs=50)
            signal = module._resample(signal, 50, 20)
            y20 = y[np.round(np.linspace(0, len(y)-1, len(signal))).astype(int)]
            for w, row in enumerate(module._sliding_window(signal, y20, size=60, step=60)):
                x = np.array([row[k] for k in COLS]).reshape(6, 60)
                x[:3] *= 9.80665
                arrays.append(x)
                frame_ids.append(ix[150*w:150*(w+1)])
                meta.append((user, rec, w, row['standard activity code']))
    df = pd.DataFrame(meta, columns=['user', 'rec', 'window', 'label'])
    signal = np.stack(arrays)
    return df, signal if return_signal else features(signal), frame_ids


def source():
    with ZipFile(DATA / 'DAGHAR_standardized_v2.zip') as z:
        raw = pd.read_csv(z.open('standardized_view/UCI/train.csv'))
    x = features(raw[COLS].to_numpy().reshape(-1, 6, 60))
    df = raw.rename(columns={'serial': 'rec', 'activity code': 'activity', 'standard activity code': 'label'})[['user','rec','activity','window','label']].astype(int)
    provenance = pd.read_csv(ROOT / 'experiments/recording_provenance/source_windows_v2.csv.gz').query("dataset=='UCI' and split=='train'").copy()
    provenance['rec'] = provenance.record.str.extract(r'exp(\d+)').astype(int)
    keys = ['user','rec','activity','window']
    joined = df.merge(provenance[keys+['source_intervals_inclusive']], on=keys, how='left', sort=False, validate='one_to_one')
    assert joined.source_intervals_inclusive.notna().all() and df.equals(joined[df.columns])
    return joined, x


def exposure(df, chosen, test, raw_frames):
    seen = {}
    for r in df.loc[chosen].itertuples():
        if r.user not in TARGET:
            continue
        for interval in r.source_intervals_inclusive.split('|'):
            a, b = map(int, interval.split('-'))
            seen.setdefault(r.rec, set()).update(range(a,b+1))
    return np.array([sum(t in seen.get(r.rec, ()) for t in raw_frames[r.Index]) for r in test.itertuples()])


def run():
    df, x = source()
    hm, hx, raw_frames = hapt()
    train, test = hm[hm.user <= 21], hm[hm.user >= 28]
    gold = pd.read_csv(CYCLE / 'experiment/swav_windows.csv.gz')[test.columns].drop_duplicates().sort_values(['user','rec','window']).reset_index(drop=True)
    assert np.array_equal(test.to_numpy(),gold.to_numpy()) and len(test) == 570
    full = exposure(df, df.index, test, raw_frames)
    old = pd.read_csv(CYCLE / 'experiment/raw_overlap.csv.gz').query("target=='SwAV-HAPT' and split=='test'").copy()
    old['rec'] = old.record.str.extract(r'exp(\d+)').astype(int)
    assert np.array_equal(test.merge(old, on=list(test.columns), validate='one_to_one').n_seen, full)
    assert sum(full>0) == 424
    counts = df.groupby(['user','label']).size().unstack()
    counts.to_csv(HERE/'available_source.csv')
    quota = counts.loc[list(DONORS+TARGET)].min(axis=0)
    common = df.index[df.user<=21].to_numpy()
    assert df.loc[common,'user'].nunique()==14 and len(train.user.unique())==21
    sets = [('core', 0, (), common)]
    for seed in range(271,276):
        picks = {}
        for u in DONORS+TARGET:
            picks[u] = []
            for y,n in quota.items():
                rng = np.random.default_rng([seed,u,y])
                ids = df.index[(df.user==u)&(df.label==y)]
                picks[u].extend(rng.choice(ids,n,replace=False))
        for group in [TARGET,*combinations(DONORS,3)]:
            arm = 'exposed' if group==TARGET else 'donor'
            sets.append((arm, seed, group, np.sort(np.r_[common, np.concatenate([picks[u] for u in group])].astype(int))))
    predictions, rows, members = [], [], []
    for arm, seed, people, ids in sets:
        roster = '-'.join(map(str,people)) or 'none'
        view = make_pipeline(StandardScaler(),PCA(n_components=16,svd_solver='full')).fit(x[ids])
        clf = LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=271)
        clf.fit(view.transform(hx[train.index]),train.label)
        pred = clf.predict(view.transform(hx[test.index]))
        win = test.copy()
        win['prediction'] = pred
        win['n_source_samples'] = exposure(df,ids,test,raw_frames)
        win['arm'], win['seed'], win['people'] = arm, seed, roster
        predictions.append(win)
        if people:
            member = df.loc[ids,:].query('user>21').copy()
            member['seed'], member['people'] = seed, roster
            members.append(member)
        for person,g in [('all',win),*win.groupby('user')]:
            transition = g.label==6
            right = g.label==g.prediction
            rows.append((arm,seed,roster,person,len(ids),len(g),right.sum(),transition.sum(),(right&transition).sum(),(g.n_source_samples>0).sum(),g.n_source_samples.sum()))
    cols = ['arm','seed','people','test_person','source_windows','n','correct','transitions','transition_correct','overlap_windows','overlap_samples']
    scores = pd.DataFrame(rows,columns=cols)
    scores.to_csv(HERE/'scores.csv', index=False)
    pd.concat(predictions).to_csv(HERE/'predictions.csv.gz',index=False)
    pd.concat(members).to_csv(HERE/'source_selections.csv.gz',index=False)
    hm.groupby(['user','label']).size().unstack(fill_value=0).to_csv(HERE/'hapt_counts.csv')
    print(scores.query("test_person=='all'").groupby('arm')[['correct','transition_correct','overlap_windows','source_windows']].agg(['min','mean','max']).to_string())


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
