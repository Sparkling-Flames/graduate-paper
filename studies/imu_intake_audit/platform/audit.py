"""Audit the public DSA archive without exporting subject names, paths or time stamps."""
import argparse
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parents[1]
sys.path.insert(0, str(STUDIES / 'imu_validation_dec/slow'))
import run as frozen
from evaluate import G, opening, decisions

FILES = ('Accelerometer.csv', 'Linear Acceleration.csv', 'Gyroscope.csv')


def read_stream(z, path, app):
    with z.open(path) as f:
        cols = next(csv.reader([f.readline().decode('utf-8-sig')]))
        if app == 'PhyPhox':
            assert cols == ['time', 'x', 'y', 'z'], cols
            idx, scale = 0, 1
        else:
            assert app == 'DSACollector' and cols == ['sys_time', 'event_time', 'x', 'y', 'z'], cols
            idx, scale = 1, 1e-9
        v = np.loadtxt(f, delimiter=',', ndmin=2)
    if v.size == 0:
        return np.empty(0), np.zeros((0, 3))
    return v[:, idx] * scale, v[:, -3:]


def physical_check(total, linear):
    # Only the total channel and independently estimated linear channel enter this diagnostic.
    t, a = total
    u, b = linear
    if min(len(t), len(u)) < 2 or np.any(np.diff(u) < 0) or np.any(np.diff(t) < 0):
        return {}
    good = (u >= t[0]) & (u <= t[-1])
    if not good.any():
        return {}
    ti, b = u[good], b[good]
    raw = np.stack([np.interp(ti, t, ax) for ax in a.T], axis=1)
    result = dict(total_norm_median=float(np.nanmedian(np.linalg.norm(raw, axis=1))))
    for name, factor in [('same', 1), ('lin_times_g', G)]:
        gravity = np.linalg.norm(raw-b*factor, axis=1)
        result[name+'_gravity_error'] = np.nanmedian(abs(gravity-G))
    return result


def run(archive, train):
    # Frozen UCI rules and trees, using datasets from the supplied cache.
    assert train.name == 'DAGHAR_standardized_v2.zip' and train.parent.name == 'data'
    frozen.ROOT = train.parent.parent
    refs, trees = frozen.sources()
    inv, scored = [], []
    with ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        folders = sorted({name.rsplit('/', 1)[0] for name in names if name.rsplit('/',1)[-1] in FILES})
        seen = {}
        for ordinal, folder in enumerate(folders, start=1):
            _, app, condition, _ = folder.split('/')
            record = f'D{ordinal:04d}'
            paths = [folder+'/'+file for file in FILES]
            signature = tuple((info.file_size, info.CRC) for info in [z.getinfo(f) for f in paths[1:]])
            prior = seen.get(signature)
            if prior is not None:
                prior_folder, prior_id = prior
                assert all(z.read(folder+'/'+k)==z.read(prior_folder+'/'+k) for k in FILES[1:])
            else:
                seen[signature] = (folder, record)
            streams = [read_stream(z, folder+'/'+file, app) for file in FILES]
            total, linear, gyro = streams
            ta, a = linear
            tg, g = gyro
            x, info, why = opening(dict(t_acc=ta,t_gyro=tg,acc=a,gyro=g))
            inv.append(dict(record=record, collector=app, device=condition.split('_')[0],
                            linear_samples=len(ta), gyro_samples=len(tg), status=why,
                            duplicate_of=prior[1] if prior else None,
                            continuous_span_s=info.get('span_observed_s', np.nan),
                            **physical_check(total, linear)))
            if x is None or prior:
                continue
            for i, view in enumerate((x, frozen.centered(x))):
                for d in decisions(view, refs[i], '', ''):
                    if d['policy']!='forced' or (i and d['method']!='paired_ratio'):
                        continue
                    name = 'demean_paired_ratio' if i else d['method']
                    scored.append(dict(record=record, method=name, convert=d['choice']=='convert',
                                       agree=d['agree_subgroups'], distance=d['distance']))
            feat = frozen.waveform.features(x)
            for dual, model in enumerate(trees):
                probs = model.predict_proba(frozen.waveform.encode(feat,dual,False))[:,1]
                mid = np.median(probs)
                agree = ((np.median(probs.reshape(4,-1),axis=1)>.5)==(mid>.5)).sum()
                scored.append(dict(record=record, method=['acc_tree','dual_tree'][dual], convert=mid>.5,
                                   agree=agree,distance=-abs(mid-.5)))
    inv, scores = pd.DataFrame(inv), pd.DataFrame(scored)
    assert inv.record.is_unique and scores.groupby('record').size().eq(6).all()
    score_inputs = sorted(scores.record.unique())
    tickets = dict(zip(score_inputs,np.random.default_rng(917).permutation(len(score_inputs))))
    scores['ticket'] = scores.record.map(tickets)
    scores.sort_values(['method','agree','distance','ticket'],ascending=[True,False,True,True],inplace=True)
    scores['at_main_budget'] = scores.groupby('method').cumcount() < round(len(score_inputs)*13/17)
    inv.to_csv(HERE/'recordings.csv.gz', index=False)
    scores.to_csv(HERE/'native_predictions.csv', index=False)
    unique = inv[inv.duplicate_of.isna()].copy()
    unique['delta'] = unique.lin_times_g_gravity_error - unique.same_gravity_error
    results = []
    for name, sample in [('all',unique), ('iPhone 7',unique[unique.device=='ip7']), ('Android',unique[unique.device!='ip7'])]:
        delta = sample.delta
        si = sample.same_gravity_error
        alt = sample.lin_times_g_gravity_error
        results.append(dict(scope=name, records=len(sample),median_si=si.median(),median_alt=alt.median(),
                            min_delta=delta.min(),median_delta=delta.median(),max_delta=delta.max(),
                            delta_over_zero=int((delta>0).sum()),delta_under_point1=int((delta<.1).sum()),
                            delta_at_least_half=int((delta>=.5).sum()),delta_at_least_one=int((delta>=1).sum()),
                            twofold_and_half=int(((alt>=2*si)&(delta>=.5)).sum())))
    pd.DataFrame(results).to_csv(HERE/'physics_summary.csv',index=False)
    for (app, device), rows in unique.groupby(['collector','device']):
        print(app,device,len(rows),rows.status.value_counts().to_dict(),rows.total_norm_median.median(),
              int((rows.same_gravity_error < rows.lin_times_g_gravity_error).sum()),rows.same_gravity_error.count())
    for method, rows in scores.groupby('method'):
        print(method, len(rows),int(rows.convert.sum()),int(rows.at_main_budget.sum()),int((rows.at_main_budget & rows.convert).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('uci_archive', type=Path)
    args = parser.parse_args()
    run(args.archive, args.uci_archive)
