"""Fit once, lock calibration thresholds, then measure matched notification counts."""
from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.signal import lfilter
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA = HERE.parents[1] / "data/FoG_STAR_17838806.csv"
CHANNELS = [f"{pos}_{sensor}_{axis}" for pos in ("ankleL","ankleR","back")
            for sensor in ("acc","gyro") for axis in "xyz"]
TARGETS = ("fog","sit_to_stand")
BUDGETS = (6,12,24)
TH = np.arange(1,1000)/1000
RULES = ("A","B","C","D","EMA")
PEOPLE = np.random.default_rng(117).permutation(np.arange(1,23))


def features(x, grid):
    pieces = []
    freq = np.fft.rfftfreq(120, 1/60)
    for ix in np.array_split(grid, max(1,(len(grid)+399)//400)):
        w = x[ix[:,None] + np.arange(-119,1)]
        cols = [w[:,-1]]
        for s in (w,w[:,-30:]):
            cols.extend([s.mean(1),s.std(1),s.min(1),s.max(1),np.abs(np.diff(s,axis=1)).mean(1)])
        power = np.abs(np.fft.rfft(w*np.hanning(120)[None,:,None],axis=1))**2
        cols.extend(np.log1p(power[:,(freq>=a)&(freq<b)].sum(1)) for a,b in ((.5,3),(3,8)))
        pieces.append(np.column_stack(cols).astype(np.float32))
    return np.vstack(pieces)


def records(people):
    cols = ["subjectID","sessionID","taskID","timestamp","fog","activity",*CHANNELS]
    parts = [c[c.subjectID.isin(people)] for c in pd.read_csv(DATA,usecols=cols,chunksize=100000)]
    d = pd.concat(parts,ignore_index=True)
    assert set(d.subjectID)==set(people)
    result = []
    for (pid,session),df in d.groupby(["subjectID","sessionID"],sort=False):
        t = df.timestamp.to_numpy(float)
        x = df[CHANNELS].to_numpy(np.float32)
        ids = df.taskID.to_numpy()
        act, fog = df.activity.to_numpy(), df.fog.to_numpy()
        valid = np.isfinite(x).all(1) & np.isfinite(t) & np.isin(fog,[0,1]) & np.isin(act,np.arange(1,8))
        cuts = np.r_[0,np.flatnonzero((np.diff(t)<=0)|(np.diff(t)>1.5/60)|
                    (ids[1:]!=ids[:-1])| (valid[1:]!=valid[:-1]))+1,len(t)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            if not valid[a] or b-a<=180:
                continue
            grid = np.arange(119,b-a,6)
            labels = np.stack([fog[a:b]==1,act[a:b]==4])
            result.append(dict(person=int(pid),rec=f"P{pid}_S{session}_T{ids[a]}_r{a}",grid=grid,
                t=t[a:b],labels=labels,x=features(x[a:b],grid)))
    return result


def train_models(train, targets=TARGETS):
    x = np.vstack([r["x"][::2] for r in train])
    models = []
    for target in range(len(targets)):
        y = np.concatenate([r["labels"][target,r["grid"][::2]] for r in train])
        model = RandomForestClassifier(n_estimators=140,min_samples_leaf=3,
                             class_weight="balanced_subsample",random_state=117,n_jobs=4)
        model.fit(x,y)
        assert list(model.classes_)==[False,True]
        models.append(model)
    return models


def scores(prob,rule,phase=0):
    if rule=="EMA":
        decay=2**(-1/3)
        return lfilter([1-decay],[1,-decay],prob,zi=[decay*prob[0]])[0]
    lags = {"A":[0,5,10],"B":[0,5,10],"C":range(11),"D":[0,1,2]}[rule]
    span=max(lags)
    out=np.full(len(prob),np.nan)
    out[span:]=np.minimum.reduce([prob[span-k:len(prob)-k] for k in lags])
    if rule=="A":
        out[np.arange(len(prob))%5!=phase]=np.nan
    return out


def prepare(records_,models,targets=TARGETS):
    streams = {target:[] for target in targets}
    for r in records_:
        grid,t=r["grid"],r["t"]
        for k,(target,model) in enumerate(zip(targets,models)):
            y=r["labels"][k]
            # Common warm-up ends at the eleventh dense score. Exclude the
            # remainder of an already active episode whose onset was censored.
            start=grid[10]
            if y[start] and y[start-1]:
                ends=np.flatnonzero(~y[start:])
                if not len(ends): continue
                start+=ends[0]
            bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
            segs=[(t[a],t[b-1]) for a,b in zip(bounds[:-1],bounds[1:]) if y[a] and a>=start]
            ons=np.array([a for a,_ in segs])
            end=np.array([b for _,b in segs])
            decision_t=r.get("decision_t",t[grid])
            arm=decision_t>=t[start]
            ts=decision_t[arm]
            if not len(ts): continue
            # Previous scores (even before the start of scoring) remain causal inputs.
            prob=model.predict_proba(r["x"])[:,1]
            idx=np.searchsorted(ons,ts,side="right")-1
            if len(ons):
                j=np.maximum(idx,0)
                idx[(idx<0)|(ts>end[j]+1e-8)|(ts>ons[j]+5+1e-8)]=-1
            streams[target].append(dict(person=r["person"],rec=r["rec"],t=ts,
                pred=prob,arm=arm,ons=ons,end=end,idx=idx,
                hours=(t[-1]-t[start]+r.get("sample_dt",1/60))/3600))
    return streams


@njit
def evaluate_curve(s,t,idx,ons,thresholds):
    nf=np.zeros(len(thresholds),np.int64)
    nh=nf.copy()
    delay=np.zeros(len(thresholds))
    for k,theta in enumerate(thresholds):
        prev=False
        last=-1e12
        last_event=-1
        for i,v in enumerate(s):
            if np.isnan(v): continue
            current=v>=theta
            if current and not prev and t[i]-last>=1-1e-7:
                last=t[i]
                e=idx[i]
                if e>=0 and e!=last_event:
                    nh[k]+=1
                    delay[k]+=t[i]-ons[e]
                    last_event=e
                else: nf[k]+=1
            prev=current
    return nf,nh,delay


def curve(streams,rules=RULES,phase=0):
    rows=[]
    for target,rs in streams.items():
        ne=sum(len(r["ons"]) for r in rs)
        hours=sum(r["hours"] for r in rs)
        for rule in rules:
            result=np.zeros((3,len(TH)))
            for r in rs:
                s=scores(r["pred"],rule,phase)[r["arm"]]
                result+=np.array(evaluate_curve(s,r["t"],r["idx"],r["ons"],TH))
            fp,hit,delays=result
            rows.append(pd.DataFrame(dict(target=target,rule=rule,threshold=TH,
                 fp=fp.astype(int),hits=hit.astype(int),events=ne,hours=hours,
                 fph=fp/hours,loss=(delays+5*(ne-hit))/ne)))
    return pd.concat(rows,ignore_index=True)


def locked_thresholds(c):
    rows=[]
    for (target,rule),g in c.groupby(["target","rule"]):
        for budget in BUDGETS:
            row=g.assign(distance=(g.fph-budget).abs()).sort_values(
                ["distance","hits","loss","threshold"],ascending=[True,False,True,False]).iloc[0]
            rows.append(dict(target=target,rule=rule,budget=budget,threshold=row.threshold,
                             cal_fp=row.fp,cal_hours=row.hours,cal_fph=row.fph))
    return pd.DataFrame(rows)


def selected(test,locked):
    chosen=[]
    for (target,budget),params in locked.groupby(["target","budget"]):
        rows=test[test.target==target]
        common=set.intersection(*(set(g.fp) for _,g in rows.groupby("rule")))-{0}
        if not common: raise ValueError("No nonzero shared count; use protocol interpolation")
        hours=rows.hours.iloc[0]
        count=min(common,key=lambda x:(abs(x-budget*hours),x))
        for prm in params.itertuples():
            g=rows[rows.rule==prm.rule]
            matched=g[g.fp==count].assign(distance=lambda x:(x.threshold-prm.threshold).abs())
            matched=matched.sort_values(["distance","threshold"],ascending=[True,False]).iloc[0]
            frozen=g[g.threshold==prm.threshold].iloc[0]
            for mode,row in [("matched",matched),("locked",frozen)]:
                chosen.append(dict(**row.to_dict(),mode=mode,budget=budget))
    return pd.DataFrame(chosen)


def notifications(r,rule,theta,phase=0):
    values=scores(r["pred"],rule,phase)[r["arm"]]
    keep=np.flatnonzero(np.isfinite(values))
    above=values[keep]>=theta
    crossings=keep[above & ~np.r_[False,above[:-1]]] if len(above) else []
    last=-np.inf
    seen=set()
    delays=np.full(len(r["ons"]),np.nan)
    alerts=[]
    for i in crossings:
        t=r["t"][i]
        if t-last<1-1e-7:continue
        last=t
        e=int(r["idx"][i])
        hit=e>=0 and e not in seen
        if hit:
            seen.add(e)
            delays[e]=t-r["ons"][e]
        alerts.append((t,e,hit))
    return delays,alerts


def audit(streams,chosen,out=OUT):
    person_rows,event_rows,alarm_rows=[],[],[]
    for row in chosen.itertuples():
        nfp=nh=0
        for r in streams[row.target]:
            delays,alerts=notifications(r,row.rule,row.threshold)
            hits=np.isfinite(delays)
            fp=len(alerts)-hits.sum()
            nh+=hits.sum()
            nfp+=fp
            key=dict(target=row.target,budget=row.budget,mode=row.mode,rule=row.rule,
                     person=r["person"],record=r["rec"])
            person_rows.append(dict(**key,events=len(delays),hits=hits.sum(),fp=fp,hours=r["hours"],
                                    loss_sum=np.where(hits,delays,5).sum()))
            event_rows.extend(dict(**key,event=i,onset=a,end=b,delay=d) for i,(a,b,d)
                                in enumerate(zip(r["ons"],r["end"],delays)))
            if row.budget==12:
                alarm_rows.extend(dict(**key,time=t,event=e,hit=h) for t,e,h in alerts)
        assert nh==row.hits and nfp==row.fp
    g=["target","budget","mode","rule","person"]
    people=pd.DataFrame(person_rows).groupby(g,as_index=False)[["events","hits","fp","hours","loss_sum"]].sum()
    people.to_csv(out/"people.csv",index=False)
    events=pd.DataFrame(event_rows)
    events.to_csv(out/"events.csv.gz",index=False)
    pd.DataFrame(alarm_rows).to_csv(out/"alarms_at_12.csv.gz",index=False)
    return events


def contrasts(events,persons,out):
    rows=[]
    for key,g in events.groupby(["target","budget","mode"]):
        wide=g.pivot(index=["person","record","event"],columns="rule",values="delay")
        # People with no events also enter participant-level resampling.
        draws=np.random.default_rng(117).integers(0,len(persons),(5000,len(persons)))
        for a,b in combinations(RULES,2):
            common=wide[a].notna() & wide[b].notna()
            stats=pd.DataFrame(dict(n=np.ones(len(wide)),both=common.astype(int),
                    gain=wide[b].notna().astype(int)-wide[a].notna().astype(int),
                    loss=wide[b].fillna(5)-wide[a].fillna(5),
                    delta=(wide[b]-wide[a]).fillna(0))).groupby(level="person").sum().reindex(persons,fill_value=0)
            result=dict(target=key[0],budget=key[1],mode=key[2],comparison=b+"-"+a,
                        common=int(common.sum()),only_second=int((wide[b].notna() & wide[a].isna()).sum()),
                        only_first=int((wide[a].notna() & wide[b].isna()).sum()))
            for name,den in [("gain","n"),("loss","n"),("delta","both")]:
                total=stats[den].sum()
                result[name]=stats[name].sum()/total if total else np.nan
                ds=stats[den].to_numpy()[draws].sum(1)
                ns=stats[name].to_numpy()[draws].sum(1)
                ci=np.quantile(ns[ds>0]/ds[ds>0],[.025,.975]) if np.any(ds>0) else [np.nan]*2
                result[name+"_lo"],result[name+"_hi"]=ci
            rows.append(result)
    pd.DataFrame(rows).to_csv(out/"contrasts.csv",index=False)


def experiment(loader,train,cal,test_people,targets,out):
    out.mkdir(exist_ok=True)
    models=train_models(loader(train),targets)
    calibration=curve(prepare(loader(cal),models,targets))
    locks=locked_thresholds(calibration)
    locks.to_csv(out/"locked_thresholds.csv",index=False)
    calibration.to_csv(out/"calibration_curve.csv.gz",index=False)
    print("Calibration locked; starting held-out evaluation.",flush=True)
    streams=prepare(loader(test_people),models,targets)
    test=curve(streams)
    test.to_csv(out/"test_curve.csv.gz",index=False)
    chosen=selected(test,locks)
    events=audit(streams,chosen,out)
    contrasts(events,test_people,out)
    med=events.groupby(["target","budget","mode","rule"]).delay.median().rename("hit_median_s")
    chosen=chosen.merge(med.reset_index(),on=["target","budget","mode","rule"])
    chosen.to_csv(out/"summary.csv",index=False)
    print(chosen.query("budget == 12")[["target","mode","rule","fp","hours","hits","events","hit_median_s"]].to_string(index=False))
    (out/"split.json").write_text(json.dumps(dict(train=train.tolist(),
                  calibration=cal.tolist(),test=test_people.tolist()),indent=2))


if __name__=="__main__":
    experiment(records,PEOPLE[:8],PEOPLE[8:12],PEOPLE[12:],TARGETS,OUT)
