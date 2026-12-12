"""Hold the task, software, test people and classes fixed across training curation."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"data"
DOMAINS=["WISDM","MotionSense","RealWorld_thigh"]
COLS=[f"{s}-{axis}-{i}" for s in ("accel","gyro") for axis in "xyz" for i in range(60)]


def load_data(z,domain,split):
    frame=pd.read_csv(z.open(f"standardized_view/{domain}/{split}.csv"),
                      usecols=["user","standard activity code","window",*COLS])
    frame=frame[frame["standard activity code"].isin([0,1,2,5])].reset_index(drop=True)
    v=frame[COLS].to_numpy().reshape(-1,6,60)
    acc=np.linalg.norm(v[:,:3],axis=1)
    gyr=np.linalg.norm(v[:,3:],axis=1)
    v=np.concatenate([v,acc[:,None,:],gyr[:,None,:]],axis=1)
    fft=np.abs(np.fft.rfft((v-v.mean(2,keepdims=True))*np.hanning(60),axis=2))**2
    hz=np.fft.rfftfreq(60,1/20)
    parts=[v.mean(2),v.std(2),np.ptp(v,axis=2),np.abs(np.diff(v,axis=2)).mean(2)]
    parts.extend(np.log1p(fft[:,:,(hz>=lo)&(hz<hi)].sum(2)) for lo,hi in [(0.3,1.5),(1.5,3),(3,6),(6,10)])
    return frame[["user","standard activity code","window"]].rename(columns={"standard activity code":"label"}),np.concatenate(parts,axis=1)


def run():
    with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as z:
        train={k:load_data(z,k,"train") for k in DOMAINS}
        test={k:load_data(z,k,"test") for k in DOMAINS}
    verified=pd.read_csv(HERE.parent/"design/wisdm_window_clock.csv.gz")
    verified=verified[(verified.activity!=verified.source_activity)&(verified.max_abs_gyro_error<1e-5)]
    assert set(verified.split)=={"train"} and set(verified.activity)=={"B"} and set(verified.source_activity)=={"A"}
    contaminated=set(zip(verified.user,verified.window))
    w,x=train["WISDM"]
    y=w.label.to_numpy()
    bad=np.array([lab==5 and (uid,num) in contaminated for uid,lab,num in w.itertuples(index=False,name=None)])
    assert bad.sum()==len(verified)
    correct=y.copy()
    correct[bad]=2
    twins=set(zip(w.user[y==2],w.window[y==2]))
    assert contaminated<=twins  # Relabelling plus source-window deduplication equals removal.
    eligible=np.flatnonzero((y==5)&~bad)
    masks={"released":np.ones(len(y),bool),"remove_verified":~bad,"relabel_keep_twins":np.ones(len(y),bool)}
    for seed in range(5):
        mask=np.ones(len(y),bool)
        mask[np.random.default_rng(113+seed).choice(eligible,bad.sum(),replace=False)]=False
        masks[f"remove_valid_run_{seed}"]=mask
    rows=[]
    for condition,mask in masks.items():
        for name,clf in [
            ("forest",RandomForestClassifier(n_estimators=150,min_samples_leaf=3,n_jobs=3,random_state=271,class_weight="balanced_subsample")),
            ("logistic",make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1500,class_weight="balanced",random_state=271)))]:
            target=correct if condition=="relabel_keep_twins" else y
            clf.fit(x[mask],target[mask])
            for domain,(frame,features) in test.items():
                pred=clf.predict(features)
                for uid,g in frame.groupby("user"):
                    ix=g.index
                    rows.append((condition,name,domain,uid,len(g),g.label.nunique(),balanced_accuracy_score(g.label,pred[ix]),np.mean(g.label==pred[ix])))
    return pd.DataFrame(rows,columns=["training","model","test_domain","person","windows","classes","balanced_accuracy","accuracy"])


if __name__=="__main__":
    with threadpool_limits(limits=2):
        scores=run()
    scores.to_csv(HERE/"label_effect.csv",index=False)
    print(scores.groupby(["model","test_domain","training"]).balanced_accuracy.mean().unstack().round(4).to_string())
