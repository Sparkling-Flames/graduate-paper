"""Train matched single- and dual-sensor controls without fitting on the tested corpus."""
from pathlib import Path
from zipfile import ZipFile
import sys
import importlib.util
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
J = HERE.parent / "journal96"
sys.path.insert(0, str(J))
from evaluate import G, opening

SOURCES = {"HAR-PMD":"har_pmd", "OxIOD":"oxiod", "RIDI":"cohort"}


def sensor_features(x):
    amplitude = np.sqrt(np.mean(x*x, axis=(-1,-2))).clip(1e-12)
    energy = np.sum(abs(np.fft.rfft(x, axis=-1))**2, axis=-2)
    normalized = energy / np.maximum(energy.sum(-1, keepdims=True), 1e-30)
    peak = np.linalg.norm(x, axis=-2).max(-1) / amplitude
    # The 60 samples cover three seconds, so a frequency bin is one third of a Hz.
    bands = [normalized[:,a:b].sum(-1) for a,b in [(1,3),(3,9),(9,18),(18,31)]]
    return np.column_stack([np.log(amplitude), peak, 1-normalized[:,0], *bands])


def features(x):
    return np.column_stack([sensor_features(x[:,:3]), sensor_features(x[:,3:])])


def load():
    col = [f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
    with ZipFile(J.parents[1]/"data/DAGHAR_standardized_v2.zip") as z, z.open("standardized_view/UCI/train.csv") as f:
        train = pd.read_csv(f, usecols=col)[col].to_numpy().reshape(-1,6,60)
    windows = {"UCI":features(train)}
    ids = {}
    for name,sub in SOURCES.items():
        spec = importlib.util.spec_from_file_location("input_source", J/sub/"records.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        batch,records = [], []
        for rec in adapter.records():
            x,_,_ = opening(rec)
            if x is None:
                continue
            x[:,:3] *= rec["native_to_si"]
            batch.append(features(x))
            records.append([rec["record"],rec.get("person")])
        windows[name] = np.concatenate(batch)
        ids[name] = pd.DataFrame(records,columns=["record","person"])
    return windows, ids


def encode(v, dual, is_g):
    f = v.copy()
    if is_g:
        f[:,0] -= np.log(G)
    if dual:
        return np.column_stack([f, f[:,0]-f[:,7]])
    return f[:,:7]


def fit(train, dual, columns=None):
    xx,yy,weights = [],[],[]
    for v in train:
        for g in [False, True]:
            sample = encode(v,dual,g)
            xx.append(sample if columns is None else sample[:,columns])
            yy.append(np.full(len(v),int(g)))
            weights.append(np.full(len(v),1/len(v)))
    model = ExtraTreesClassifier(n_estimators=96,max_depth=10,min_samples_leaf=12,n_jobs=4,random_state=917)
    model.fit(np.concatenate(xx),np.concatenate(yy),sample_weight=np.concatenate(weights))
    return model


def score(model, v, meta, dual, columns=None):
    rows = []
    for is_g in [False,True]:
        sample = encode(v,dual,is_g)
        p = model.predict_proba(sample if columns is None else sample[:,columns])[:,1].reshape(-1,32)
        prob = np.median(p,axis=1)
        pick = prob>.5
        sub = np.median(p.reshape(-1,4,8),axis=2)>.5
        rows.append(meta.assign(g=int(is_g),p_g=prob,wrong=pick!=is_g,agreement=(sub==pick[:,None]).sum(1),margin=abs(prob-.5)))
    q = pd.concat(rows).sort_values(["record","g"]).reset_index(drop=True)
    q["ticket"] = np.random.default_rng(917).permutation(len(q))
    return q.sort_values(["agreement","margin","ticket"],ascending=[False,False,True]).reset_index(drop=True)


def main():
    windows,ids=load()
    all_scores=[]
    for target in SOURCES:
        for source in ["UCI","all_other_corpora"]:
            train=[v for name,v in windows.items() if name!=target and (source!="UCI" or name=="UCI")]
            for dual in [False,True]:
                model=fit(train,dual)
                q=score(model,windows[target],ids[target],dual)
                q["rank"]=np.arange(1,len(q)+1)
                q["auto"]=q["rank"]<=round(len(q)*13/17)
                all_scores.append(q.assign(target=target,source=source,sensors="dual" if dual else "acc"))
    q=pd.concat(all_scores,ignore_index=True)
    q.to_csv(HERE/"waveform_predictions.csv.gz",index=False)
    q["si_wrong"]=q.wrong & q.g.eq(0)
    q["g_wrong"]=q.wrong & q.g.eq(1)
    keys=["target","source","sensors"]
    sel=q[q.auto]
    table=sel.groupby(keys).agg(auto=("g","size"),g_auto=("g","sum"),si_wrong=("si_wrong","sum"),g_wrong=("g_wrong","sum"))
    table.to_csv(HERE/"waveform_scores.csv")
    curves=q.sort_values(keys+["rank"]).copy()
    curves[["si_wrong","g_wrong"]]=curves.groupby(keys)[["si_wrong","g_wrong"]].cumsum()
    curves[keys+["rank","si_wrong","g_wrong"]].to_csv(HERE/"waveform_curves.csv.gz",index=False)
    by_person=q.assign(error=q.wrong&q.auto).groupby(keys+["person"],dropna=False).error.sum().unstack("sensors")
    by_person.assign(saved=by_person.acc-by_person.dual).to_csv(HERE/"waveform_people.csv")
    print(table.to_string())


if __name__=="__main__":
    main()
