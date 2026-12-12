"""Rebuild out-of-person streams and attribute deadline-limited hard-vote misses."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "studies/har_policy_20261127/research/round6_policy"
sys.path.insert(0, str(SRC))
from run_policy import ConvPolicy, predict

OUT = HERE / "results"


def opportunity():
    event_table = pd.read_csv(SRC / "events.csv").query("eligible")
    with np.load(SRC / "raw_records.npz") as raw, np.load(SRC / "timelines.npz") as grids:
        for person in (1, 2, 3):
            fold = SRC / "model_pilot" / f"fold_S{person}"
            with np.load(fold / "scaler.npz") as s:
                mean, scale = s["mean"], s["scale"]
            for method in ("ce_end", "kd_mode"):
                model = ConvPolicy()
                model.load_state_dict(torch.load(fold / "runs" / method / "last_state.pt", weights_only=True))
                for rec, rows in event_table.query("person == @person").groupby("record"):
                    valid = grids[rec + "_input_valid"]
                    start = grids[rec + "_start_index"][valid]
                    x = raw[rec + "_x"][start[:, None] + np.arange(78)].transpose(0, 2, 1)
                    pred = np.full(len(valid), -1)
                    pred[valid] = predict(model, torch.from_numpy(np.ascontiguousarray(
                        (x-mean)/scale, dtype=np.float32))).argmax(1).numpy()
                    events = [(r.event_id, r.onset_time_ms, r.stop_time_ms, r.new_label)
                              for r in rows.itertuples()]
                    yield ("OPPORTUNITY", method, person, rec, grids[rec+"_time_ms"],
                           grids[rec+"_y_end"], pred, events, 0)


def features(x):
    parts = [x[:, -1]]
    for segment in (x, x[:, -25:]):
        parts.extend([segment.mean(1), segment.std(1), segment.min(1), segment.max(1),
                      np.abs(np.diff(segment, axis=1)).mean(1)])
    return np.column_stack(parts)


def hapt():
    with ZipFile(ROOT / "data/HAPT_source.zip") as z:
        train = set(np.loadtxt(z.open("Train/subject_id_train.txt"), dtype=int).tolist())
        labels = np.loadtxt(z.open("RawData/labels.txt"), dtype=int)
        xs, ys, test = [], [], []
        for exp, person in np.unique(labels[:, :2], axis=0):
            cols = [np.loadtxt(z.open(f"RawData/{sensor}_exp{exp:02}_user{person:02}.txt"),
                               dtype=np.float32) for sensor in ("acc", "gyro")]
            x = np.column_stack(cols)
            assert np.isfinite(x).all()
            rec = f"exp{exp:02}"
            y = np.full(len(x), -1)
            events = []
            for _, _, cls, a, b in labels[labels[:, 0] == exp]:
                assert 1 <= a <= b <= len(x) and (y[a-1:b] == -1).all()
                y[a-1:b] = cls
                if cls >= 7:
                    events.append((f"{rec}:{a}", (a-1)*20, (b-1)*20, cls))
            grid = np.arange(129, len(x), 5 if person not in train else 10)
            if person in train:
                grid = grid[y[grid] > 0]
            data = features(x[grid[:, None] - np.arange(129, -1, -1)])
            if person in train:
                xs.append(data)
                ys.append(y[grid])
            else:
                test.append((int(person), rec, grid*20, y[grid], data, events))
        assert len(train) == 21 and len({s[0] for s in test} - train) == 9
        model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                    class_weight="balanced_subsample", random_state=117, n_jobs=4)
        model.fit(np.vstack(xs), np.concatenate(ys))
        assert list(model.classes_) == list(range(1, 13))
        for person, rec, ts, y, x, events in test:
            yield "HAPT", "forest", person, rec, ts, y, model.predict(x), events, 7


def daphnet(alternative_thresholds=False):
    records = []
    freq = np.fft.rfftfreq(128, 1/64)
    with ZipFile(ROOT/"data/Daphnet.zip") as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".txt")):
            rec = Path(name).stem
            data = np.loadtxt(z.open(name), dtype=np.int32)
            time, x, y = data[:, 0], data[:, 1:10].astype(np.float32)/1000, data[:, -1].copy()
            assert np.isin(np.diff(time), [15,16]).all() and np.isin(y,[0,1,2]).all()
            y[y==0] = -1
            boundaries = np.r_[0, np.flatnonzero(np.diff(y))+1, len(y)]
            events = [(f"{rec}:{a}", time[a], time[b-1], 2)
                      for a,b in zip(boundaries[:-1], boundaries[1:]) if y[a]==2]
            grid = np.arange(127, len(x), 6)
            parts = []
            for start in range(0, len(grid), 512):
                windows = x[grid[start:start+512,None] - np.arange(127,-1,-1)]
                power = np.abs(np.fft.rfft(windows * np.hanning(128)[None,:,None], axis=1))**2
                band = [np.log1p(power[:,(freq>=lo)&(freq<hi)].sum(1)) for lo,hi in [(0.5,3),(3,8)]]
                parts.append(np.column_stack([features(windows), *band]))
            records.append((int(rec[1:3]),rec,time[grid],y[grid],np.vstack(parts).astype(np.float32),events))
    for person in sorted({r[0] for r in records}):
        train = [r for r in records if r[0]!=person]
        xs = np.vstack([r[4][::4][r[3][::4]>0] for r in train])
        ys = np.concatenate([r[3][::4][r[3][::4]>0] for r in train])
        model = RandomForestClassifier(n_estimators=80, min_samples_leaf=3,
                    class_weight="balanced_subsample", random_state=117, n_jobs=4)
        model.fit(xs, ys)
        for pid,rec,t,y,x,events in records:
            if pid == person:
                prob = model.predict_proba(x)[:,1]
                for threshold in ((.25,.5,.75) if alternative_thresholds else (.5,)):
                    name = "forest" if threshold==.5 else f"forest_{threshold}"
                    yield "Daphnet",name,person,rec,t,y,np.where(prob>threshold,2,1),events,2


def agreement(p, offsets):
    last = max(offsets)
    result = np.zeros(len(p), dtype=bool)
    if len(p) > last:
        result[last:] = np.logical_and.reduce([p[last-i:len(p)-i] == p[last:] for i in offsets])
    return result & (p >= 0)


def clock_controls(stream, notification_rows=None):
    dataset, method, person, rec, t, y, p, events, min_class = stream
    rows, alarms = [], []
    tick = 93.75 if dataset == "Daphnet" else 100
    for rule, step, offsets in [("A",5,[0,1,2]),("B",1,[0,5,10]),
                                ("C",1,list(range(11))),("D",1,[0,1,2])]:
        for phase in range(step):
            ts, truth, pred = (v[phase::step] for v in (t,y,p))
            ok = agreement(pred, offsets) & (pred >= min_class)
            # Break at any input/time discontinuity throughout the evidence span.
            span = max(offsets)
            bad = (~np.isfinite(ts)) | (pred < 0)
            c = np.r_[0,np.cumsum(bad)]
            ok[span:] &= c[span+1:]==c[:len(ts)-span]
            broken = np.r_[0,np.cumsum(np.diff(ts)>1.5*step*tick)]
            ok[span:] &= broken[span:]==broken[:len(ts)-span]
            known = (truth >= 0) & (pred >= 0)
            rising = ok & ~np.r_[False, ok[:-1] & (pred[:-1]==pred[1:])]
            key = dict(dataset=dataset, model=method, person=person, record=rec, rule=rule, phase=phase)
            if notification_rows is not None:
                for hold in (0,1000,3000):
                    last = {}
                    alerts = []
                    for j in np.flatnonzero(rising):
                        cls = pred[j]
                        if ts[j] - last.get(cls,-np.inf) >= hold:
                            alerts.append(j)
                            last[cls] = ts[j]
                    alerts = np.array(alerts,dtype=int)
                    wrong = known[alerts] & (pred[alerts]!=truth[alerts])
                    # Disjoint reference intervals; only the first notification credits each target episode.
                    detected = sum(np.any((pred[alerts]==cls) & (ts[alerts]>=a) &
                                   (ts[alerts]<=min(a+5000,b))) for _,a,b,cls in events)
                    notification_rows.append(dict(**key,hold_ms=hold,events=len(events),detected=detected,
                            false_starts=wrong.sum(),known_hours=known.sum()*tick*step/3.6e6))
            alarms.append(dict(**key,wrong_starts=int((rising & known & (truth!=pred)).sum()),
                               known_hours=known.sum()*tick*step/3.6e6,
                               wrong_points=int((ok & known & (truth!=pred)).sum()),known_points=known.sum()))
            for event,onset,stop,target in events:
                lo,hi = ts.searchsorted(onset),ts.searchsorted(min(onset+5000,stop),side="right")
                ix = np.flatnonzero(ok[lo+span:hi] & (pred[lo+span:hi]==target))
                delay = (ts[lo+span+ix[0]]-onset)/1000 if len(ix) else np.nan
                rows.append(dict(**key,event=event,target=target,hit=bool(len(ix)),delay=delay))
    return rows,alarms


def score(streams):
    rows, burdens, clocks, alarms = [], [], [], []
    for stream in streams:
        dataset, method, person, rec, ts, truth, pred, events, min_class = stream
        r, a = clock_controls(stream)
        clocks.extend(r)
        alarms.extend(a)
        for stride in (1, 5, 10):
            for phase in range(stride):
                t, y, p = (v[phase::stride] for v in (ts, truth, pred))
                key = dict(dataset=dataset, model=method, person=person, record=rec,
                           stride=stride, phase=phase)
                for event, onset, stop, target in events:
                    lo = t.searchsorted(onset)
                    hi = t.searchsorted(min(stop, onset+5000), side="right")
                    q = p[lo:hi]
                    assert (q >= 0).all() and (y[lo:hi] == target).all()
                    votes = np.flatnonzero(q == target)
                    gap = int((votes[2:] - votes[:-2] - 2).min()) if len(votes) >= 3 else -1
                    # Independent rolling-count implementation verifies the gap identity.
                    for b in (0, 1, 2):
                        spans = np.cumsum(np.r_[0, q == target])
                        right = np.arange(1, len(q)+1)
                        direct = np.any(spans[right]-spans[np.maximum(0, right-3-b)] >= 3)
                        assert direct == (0 <= gap <= b)
                    reason = ("clock" if len(q)<3 else "votes" if len(votes)<3 else
                              "interrupted" if gap else "hit")
                    rows.append(dict(**key, event=event, target=target, duration_ms=stop-onset,
                                     slots=len(q), correct=len(votes), min_interruptions=gap, reason=reason))
                # Endpoint burden. Require all contributing time points to be input-valid
                # and clock-contiguous. Truth is used only at the current decision.
                for b in (0, 1, 2):
                    match = np.ones(len(p), dtype=int)
                    span_ok = p >= 0
                    for lag in range(1, 3+b):
                        prev_ok = np.r_[np.zeros(1,dtype=bool), (np.diff(t)<=150*stride)]
                        span_ok = prev_ok & np.r_[False, span_ok[:-1]] & (p >= 0)
                        match[lag:] += (p[lag:] == p[:-lag]) & span_ok[lag:]
                    confirmed = (match >= 3) & (p >= min_class)
                    known = (y >= 0) & (p >= 0)
                    burdens.append(dict(**key, b=b, known=int(known.sum()),
                                        wrong=int((confirmed & known & (p!=y)).sum()),
                                        confirmed=int((confirmed & known).sum())))
    pd.DataFrame(clocks).to_csv(OUT/"clock_events.csv.gz",index=False)
    pd.DataFrame(alarms).to_csv(OUT/"clock_burden.csv",index=False)
    return pd.DataFrame(rows), pd.DataFrame(burdens)


def summarize(frame):
    f = frame.copy()
    for reason in ("clock", "votes", "interrupted", "hit"):
        f[reason] = f.reason == reason
    f["three_of_four"] = f.min_interruptions.between(0, 1)
    f["three_of_five"] = f.min_interruptions.between(0, 2)
    keys = ["dataset","model","person","event"]
    ref = f[f.stride == 1].set_index(keys).hit
    f["dense_hit"] = ref.reindex(pd.MultiIndex.from_frame(f[keys])).to_numpy()
    f["lost_when_denser"] = f.hit & ~f.dense_hit
    f["gained_when_denser"] = ~f.hit & f.dense_hit
    cols = ["clock","votes","interrupted","hit","three_of_four","three_of_five",
            "lost_when_denser","gained_when_denser"]
    for name, extra in [("summary",[]),("by_person",["person"]),("by_class",["target"])]:
        g = f.groupby(["dataset","model","stride",*extra])
        summary = g[cols].mean()
        summary["events"] = g.event.nunique()
        summary["event_phases"] = g.size()
        summary.to_csv(OUT / (name+".csv"))
    return f


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    from itertools import chain
    events, burden = score(chain(opportunity(), hapt(), daphnet()))
    scored = summarize(events)
    prior = pd.read_csv(SRC / "continuous/event_scores.csv")
    old = prior[prior.method.isin(["ce_end","kd_mode"])].set_index(["event_id","method"]).detected
    new = scored.query("dataset == 'OPPORTUNITY' and stride == 1").set_index(["event","model"]).hit
    assert len(old) == len(new) == 1610 and np.array_equal(old.sort_index(), new.sort_index())
    events.to_csv(OUT / "event_phases.csv.gz", index=False)
    burden.to_csv(OUT / "burden.csv", index=False)
    print(pd.read_csv(OUT/"summary.csv").round(4).to_string(index=False))
