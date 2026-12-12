"""Verify published 20 Hz waveforms against the original 50 Hz gyroscopes."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from hhar import HERE, DATA

GYRO=[f"gyro-{axis}-{i}" for axis in "xyz" for i in range(60)]


def split_file(archive,dataset,split):
    suffix=f"{dataset}/{split}.csv"
    names=[n for n in archive.namelist() if n==suffix or n.endswith("/"+suffix)]
    assert len(names)==1, names
    return archive.open(names[0])


def source_groups(archive,dataset,groups):
    if dataset=="MotionSense":
        for key,rows in groups.groupby("csv"):
            with archive.open("A_DeviceMotion_data/"+key) as f:
                signal=pd.read_csv(f,usecols=[f"rotationRate.{a}" for a in "xyz"]).to_numpy()
            yield key, rows, signal, np.arange(len(signal))
        return
    with archive.open("RawData/labels.txt") as f:
        bouts=np.loadtxt(f,dtype=int)
    for (trial,user),rec in groups.groupby(["serial","user"]):
        key=f"gyro_exp{int(trial):02}_user{int(user):02}.txt"
        with archive.open("RawData/"+key) as f:
            raw=np.loadtxt(f)
        for action, rows in rec.groupby("activity code"):
            ix=np.concatenate([np.arange(a,b+2) for a,b in bouts[(bouts[:,0]==trial)&(bouts[:,2]==action),3:5]])
            yield key,rows,raw,ix


def audit(version):
    result=[]
    with ZipFile(DATA/f"DAGHAR_standardized_{version}.zip") as z:
        for dataset,rawfile in [("MotionSense","MotionSense_A_DeviceMotion.zip"),("UCI","HAPT_source.zip")]:
            partitions=[]
            for split in ["train","validation","test"]:
                with split_file(z,dataset,split) as f:
                    frame=pd.read_csv(f,usecols=lambda c:c in GYRO or c in ["csv","serial","user","activity code","window","index"])
                frame["split"]=split
                partitions.append(frame)
            with ZipFile(DATA/rawfile) as source:
                for rec,rows,raw,ix in source_groups(source,dataset,pd.concat(partitions)):
                    bank=resample_poly(raw[ix],2,5,axis=0,padtype="mean")
                    for _,row in rows.iterrows():
                        n=int(row["window"])
                        recorded=int(row["index"])
                        segment=ix[150*n:150*(n+1)]
                        start=segment[0]
                        value=row[GYRO].to_numpy(float).reshape(3,60).T
                        derived=bank[60*n:60*(n+1)]
                        assert value.shape==derived.shape
                        residual=np.max(np.abs(value-derived))
                        gaps=np.diff(segment)!=1
                        # Keep contiguous raw intervals, including for stitched windows.
                        runs=np.split(segment,np.flatnonzero(gaps)+1)
                        ranges="|".join(f"{x[0]}-{x[-1]}" for x in runs)
                        hits=np.isin(segment,np.arange(recorded,recorded+150)).sum()
                        result.append((dataset,row["split"],int(row.user),rec,int(row["activity code"]),n,
                            recorded,start,(start-recorded)/50,ranges,len(runs),hits,residual))
    return pd.DataFrame(result,columns=["dataset","split","user","record","activity","window","released_index",
                  "source_start","offset_sec","source_intervals_inclusive","pieces","overlap_samples","max_abs_error"])


if __name__=="__main__":
    for version in ["v1","v2"]:
        result=audit(version)
        result.to_csv(HERE/f"source_windows_{version}.csv.gz",index=False)
        print(version,result.groupby("dataset").agg(n=("window","size"),verified=("max_abs_error",lambda x:(x<1e-5).sum()),
            max_error=("max_abs_error","max"),median_sec=("offset_sec","median"),no_overlap=("overlap_samples",lambda x:(x==0).sum()),
            stitched=("pieces",lambda x:(x>1).sum())))
