"""Locked cross-corpus inference on WISDM with opposite gyro-clock shifts."""
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.ensemble import RandomForestClassifier

HERE=Path(__file__).resolve().parent
CYCLE=HERE.parents[1]
sys.path.insert(0,str(CYCLE/"design"))
from wisdm_clock import raw, DATA

COLS=[f"{sensor}-{a}-{i}" for sensor in ("accel","gyro") for a in "xyz" for i in range(60)]
LABELS=[0,1,2,5]

def released(archive,domain,split):
    d=pd.read_csv(archive.open(f"standardized_view/{domain}/{split}.csv"),
                  usecols=["user","window","activity code","standard activity code",*COLS])
    return d[d["standard activity code"].isin(LABELS)].reset_index(drop=True)

def max_gap(time,g):
    lo=max(0,np.searchsorted(time,g[0],side="right")-1)
    hi=min(len(time)-1,np.searchsorted(time,g[-1],side="left"))
    return np.diff(time[lo:hi+1]).max()

def target(frame):
    published=frame[COLS].to_numpy().reshape(-1,6,60)
    waves={k:[] for k in "PAR"}
    idx=[]
    log=[]
    sessions=[]
    with ZipFile(DATA/"WISDM_507.zip") as archive:
        for person,part in frame.groupby("user"):
            ar=raw(archive,person,"accel")
            gr=raw(archive,person,"gyro")
            for action,rows in part.groupby("activity code"):
                a=ar[ar.act==action]
                g=gr[gr.act==action]
                at=a.t.to_numpy(np.int64)
                gt=g.t.to_numpy(np.int64)
                assert len(at)>3 and len(gt)>3
                offset=(gt[0]-at[0])/1e9
                bad=bool((np.diff(at)<=0).any() or (np.diff(gt)<=0).any())
                sessions.append((person,action,len(rows),offset,bad))
                if not bad:
                    at=(at-at[0])/1e9
                    gt=(gt-gt[0])/1e9
                    spline=interp1d(gt,g[["x","y","z"]].to_numpy(),axis=0,kind="cubic")
                for rid,row in rows.iterrows():
                    reason="eligible"
                    error=np.nan
                    if bad:
                        reason="nonmonotone"
                    else:
                        q=(60*int(row.window)+np.arange(60))*.05
                        queries={"P":q,"A":q-offset,"R":q+offset}
                        if q[0]<at[0] or q[-1]>at[-1] or any(v[0]<gt[0] or v[-1]>gt[-1] for v in queries.values()):
                            reason="boundary"
                        elif max_gap(at,q)>.15+1e-10 or any(max_gap(gt,v)>.15+1e-10 for v in queries.values()):
                            reason="local_gap"
                        else:
                            w={k:spline(v).astype(np.float32).T for k,v in queries.items()}
                            error=np.abs(w["P"]-published[rid,3:]).max()
                            assert error<1e-5,(person,action,row.window,error)
                            for k in "PAR":
                                # P is the published gyro itself; the independent reconstruction verifies identity.
                                gyr=published[rid,3:] if k=="P" else w[k]
                                waves[k].append(np.vstack([published[rid,:3],gyr]))
                            idx.append(rid)
                    log.append((rid,person,action,int(row.window),reason,error))
    pd.DataFrame(log,columns=["row","user","activity","window","stage","P_max_error"]).to_csv(HERE/"eligibility.csv",index=False)
    pd.DataFrame(sessions,columns=["user","activity","published_n","gyro_minus_acc_start_s","nonmonotone"]).to_csv(HERE/"offsets.csv",index=False)
    return frame.loc[idx].reset_index(drop=True),{k:np.stack(arr) for k,arr in waves.items()}

def cor(a,b):
    a=a-a.mean(1,keepdims=True)
    b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)

def features(w,mode):
    a=np.linalg.norm(w[:,:3],axis=1)
    g=np.linalg.norm(w[:,3:],axis=1)
    v=np.concatenate([w[:,:3],a[:,None]],axis=1) if mode=="accel" else np.concatenate([w,a[:,None],g[:,None]],axis=1)
    f=np.abs(np.fft.rfft((v-v.mean(2,keepdims=True))*np.hanning(60),axis=2))**2
    hz=np.fft.rfftfreq(60,1/20)
    parts=[v.mean(2),v.std(2),np.ptp(v,axis=2),np.abs(np.diff(v,axis=2)).mean(2)]
    parts.extend(np.log1p(f[:,:,(hz>=lo)&(hz<hi)].sum(2)) for lo,hi in [(0.3,1.5),(1.5,3),(3,6),(6,10)])
    if mode=="synchrony":
        parts.extend(cor(w[:,i],w[:,j])[:,None] for i,j in combinations(range(6),2))
        for lag in [-6,-3,-1,0,1,3,6]:
            aa=a if lag==0 else a[:,:-lag] if lag>0 else a[:,-lag:]
            gg=g if lag==0 else g[:,lag:] if lag>0 else g[:,:lag]
            parts.append(cor(aa,gg)[:,None])
    return np.column_stack(parts)

def main():
    rows=[]
    predictions=[]
    with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as archive:
        te,waves=target(released(archive,"WISDM","test"))
        for mode in ["accel","six_axis","synchrony"]:
            target_features={k:features(waves[k],mode) for k in "PAR"}
            if mode=="accel":
                assert np.array_equal(target_features["P"],target_features["A"]) and np.array_equal(target_features["P"],target_features["R"])
            for src in ["MotionSense","RealWorld_thigh"]:
                train=released(archive,src,"train")
                x=features(train[COLS].to_numpy().reshape(-1,6,60),mode)
                clf=RandomForestClassifier(n_estimators=150,min_samples_leaf=3,n_jobs=3,random_state=271,class_weight="balanced_subsample")
                clf.fit(x,train["standard activity code"])
                scores={k:clf.predict(target_features[k]) for k in "PAR"}
                p=te[["user","window","activity code","standard activity code"]].copy()
                for k,estimate in scores.items():p[k]=estimate
                p["source"]=src
                p["readout"]=mode
                predictions.append(p)
                for user,part in te.groupby("user"):
                    for task,labs in [("four",LABELS),("dynamic",[2,5])]:
                        subset=part[part["standard activity code"].isin(labs)]
                        if len(subset)==0:continue
                        for k,pred in scores.items():
                            vals=[(pred[s.index]==label).mean() for label,s in subset.groupby("standard activity code")]
                            rows.append((src,mode,task,user,k,len(subset),len(vals),np.mean(vals)))
    d=pd.DataFrame(rows,columns=["source","readout","task","user","condition","n","classes","balanced_accuracy"])
    d.to_csv(HERE/"clock_scores.csv",index=False)
    pd.concat(predictions).to_csv(HERE/"clock_predictions.csv.gz",index=False)
    print(d.groupby(["source","readout","task","condition"]).balanced_accuracy.mean().unstack().to_string(),flush=True)
    print(pd.read_csv(HERE/"eligibility.csv").stage.value_counts())

if __name__=="__main__":
    main()
