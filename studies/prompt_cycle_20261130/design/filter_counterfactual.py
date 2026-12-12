"""Source replay of why identical acceleration copies can differ after global filtering."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter,sosfiltfilt
from wisdm_clock import HERE,DATA,clock,raw

axes=[f"accel-{axis}-{i}" for axis in "xyz" for i in range(60)]
with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as archive:
    f=next(n for n in archive.namelist() if n.endswith("WISDM/train.csv"))
    pub=pd.read_csv(archive.open(f),usecols=axes+["user","activity code","window"])
sections=[]
rows=[]
sos=butter(3,.3,"hp",fs=20,output="sos")
with ZipFile(DATA/"WISDM_507.zip") as archive:
    for uid in [1609,1616]:
        chunks=[]
        start=0
        bounds={}
        for u in [uid-1,uid,uid+1]:
            acc=raw(archive,u,"accel")
            gyro=raw(archive,u,"gyro")
            for act in "ABCDEFGHIJKLMOPQRS":
                aa=acc[acc.act==act]
                gg=gyro[gyro.act==act]
                if len(aa) and len(gg):
                    t,_=clock(aa.t.to_numpy(np.int64))
                    tg,_=clock(gg.t.to_numpy(np.int64))
                    grid=np.arange(0,t[-1],.05)
                    x=interp1d(t,aa[["x","y","z"]].to_numpy(),kind="cubic",axis=0)(grid)
                    wave=x[:min(len(grid),len(np.arange(0,tg[-1],.05)))].astype(np.float32)
                bounds[u,act]=(start,start+len(wave))
                start+=len(wave)
                chunks.append(wave)
        stream=np.vstack(chunks)
        filtered=sosfiltfilt(sos,stream,axis=0)
        records={}
        for act in ["A","B"]:
            lo,hi=bounds[uid,act]
            reset=sosfiltfilt(sos,stream[lo:hi],axis=0)
            subset=pub[(pub.user==uid)&(pub["activity code"]==act)].sort_values("window")
            idx=subset.window.to_numpy()[:,None]*60+np.arange(60)
            published=subset[axes].to_numpy().reshape(-1,3,60).transpose(0,2,1)
            rebuilt=filtered[lo:hi][idx]
            errors=np.abs(rebuilt-published).max(axis=(1,2))
            records[act]=(published,reset[idx],errors,subset.window.to_numpy(),len(reset))
        a,ar,ae,aw,n=records["A"]
        b,br,be,bw,_=records["B"]
        assert np.array_equal(aw,bw)
        for i,w in enumerate(aw):
            rows.append((uid,w,min(60*w,n-60*(w+1))/20,ae[i],be[i],np.max(np.abs(a[i]-b[i])),np.max(np.abs(ar[i]-br[i]))))
out=pd.DataFrame(rows,columns=["user","window","seconds_to_nearest_edge","global_replay_error_A","global_replay_error_B","published_pair_max_diff","per_bout_pair_max_diff"])
out.to_csv(HERE/"filter_counterfactual.csv",index=False)
print(out.describe().round(5).to_string())
print(out.nlargest(8,"published_pair_max_diff").to_string(index=False))
