"""Recover DAGHAR WISDM gyroscope windows directly from author timestamps."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"
AXES = [f"gyro-{axis}-{i}" for axis in "xyz" for i in range(60)]
KEYS = ["user", "activity code", "window"]
META = ["timestamp-gyro","timestamp-accel"]

def released(version):
    with ZipFile(DATA/f"DAGHAR_standardized_{version}.zip") as z:
        parts = []
        for split in ["train","validation","test"]:
            suffix = "WISDM/"+split+".csv"
            name = next(n for n in z.namelist() if n.endswith(suffix))
            part = pd.read_csv(z.open(name),usecols=KEYS+META+AXES)
            parts.append(part.assign(split=split))
    return pd.concat(parts).sort_values(KEYS).reset_index(drop=True)

def raw(archive, user, sensor):
    name = f"wisdm-dataset/raw/phone/{sensor}/data_{user}_{sensor}_phone.txt"
    with archive.open(name) as file:
        d=pd.read_csv(file,header=None,names=["user","act","t","x","y","z"])
    d.z=d.z.str.rstrip(";").astype(float)
    return d

def clock(stamps):
    sec=(stamps-stamps[0])/1e9
    resets=np.flatnonzero(np.diff(sec)<0)
    for i in resets:
        sec[i+1:]+=sec[i]+.05
    return sec,len(resets)

def audit():
    a,b=released("v1"),released("v2")
    equal=a.equals(b)
    rows=[]
    with ZipFile(DATA/"WISDM_507.zip") as archive:
        for user,userrows in b.groupby("user"):
            acc=raw(archive,user,"accel")
            gyro=raw(archive,user,"gyro")
            for act,g in userrows.groupby("activity code"):
                candidates=sorted(set(acc.act)&set(gyro.act))
                source_act=act if act in candidates else max(k for k in candidates if k<act)
                ga=acc[acc.act==source_act]
                gg=gyro[gyro.act==source_act]
                ta=ga.t.to_numpy(np.int64)
                tg=gg.t.to_numpy(np.int64)
                ca,ra=clock(ta)
                cg,rg=clock(tg)
                original=gg[["x","y","z"]].to_numpy()
                grid=np.arange(0,cg[-1],.05)
                wave=interp1d(cg,original,axis=0,kind="cubic")(grid).astype(np.float32)
                starts=60*g.window.to_numpy(int)
                time_index=starts[:,None]+np.arange(60)
                truth=g[AXES].to_numpy().reshape(-1,3,60).transpose(0,2,1)
                delta=(tg[0]-ta[0])/1e9
                for j,(_,r) in enumerate(g.iterrows()):
                    ix=time_index[j]
                    error=np.abs(wave[ix]-truth[j]).max()
                    lower=max(0,np.searchsorted(cg,grid[ix[0]],side="right")-1)
                    upper=min(len(cg)-1,np.searchsorted(cg,grid[ix[-1]],side="left"))
                    alower=max(0,np.searchsorted(ca,grid[ix[0]],side="right")-1)
                    aupper=min(len(ca)-1,np.searchsorted(ca,grid[ix[-1]],side="left"))
                    max_gap_g=np.max(np.diff(cg[lower:upper+1]))
                    max_gap_a=np.max(np.diff(ca[alower:aupper+1]))
                    rows.append((r.split,user,act,source_act,int(r.window),delta,error,rg,ra,
                          1/np.median(np.diff(cg)),1/np.median(np.diff(ca)),tg[0],ta[0],
                          lower,upper,tg[lower],tg[upper],grid[ix[-1]]-grid[ix[0]],r["timestamp-gyro"]-r["timestamp-accel"],max_gap_g,max_gap_a))
    out=pd.DataFrame(rows,columns=["split","user","activity","source_activity","window","initial_gyro_minus_acc_s",
        "max_abs_gyro_error","gyro_clock_resets","accel_clock_resets","median_gyro_hz","median_accel_hz",
        "raw_first_gyro_ns","raw_first_accel_ns","gyro_lower_activity_row","gyro_upper_activity_row",
        "gyro_lower_ns","gyro_upper_ns","grid_elapsed_first_last_s","published_gyro_minus_acc_ns","max_gyro_bracket_gap_s","max_accel_bracket_gap_s"])
    assert not out.duplicated(["user","activity","window"]).any()
    out.to_csv(HERE/"wisdm_window_clock.csv.gz", index=False)
    print("release_values_equal",equal, "windows",len(out),"users",out.user.nunique(),
        "pass",(out.max_abs_gyro_error<1e-5).sum(),"max",out.max_abs_gyro_error.max())
    good=out[(out.gyro_clock_resets==0)&(out.accel_clock_resets==0)]
    print("monotone",len(good),"percentiles",good.initial_gyro_minus_acc_s.abs().quantile([0,.5,.9,.99,1]).to_dict())
    groups=out.drop_duplicates(["user","activity"])
    groups[['user','activity','median_accel_hz','median_gyro_hz','initial_gyro_minus_acc_s','gyro_clock_resets','accel_clock_resets']].to_csv(HERE/"wisdm_sessions.csv",index=False)
    print("label mismatch",out[out.activity!=out.source_activity].groupby(["split","user","activity","source_activity"]).max_abs_gyro_error.agg(["size","max"]))
    per=good.groupby("user").initial_gyro_minus_acc_s.apply(lambda v:v.abs().median())
    print("median per-person absolute shift",per.quantile([0,.5,1]).to_dict())
    print('abs_shift threshold counts',{s:int((good.initial_gyro_minus_acc_s.abs()>=s).sum()) for s in [.1,.25,.5,1,3]})

if __name__=="__main__":
    audit()
