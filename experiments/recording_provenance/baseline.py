"""Paired 50 Hz control: does the source index agree before downsampling?"""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from hhar import DATA, HERE
from lineage import source_groups, split_file

if __name__=="__main__":
    audit=pd.read_csv(HERE/"source_windows_v2.csv.gz")
    keys=["dataset","split","record","activity","window"]
    rows=[]
    with ZipFile(DATA/"DAGHAR_baseline.zip") as release:
        for dataset,rawfile in [("UCI","HAPT_source.zip"),("MotionSense","MotionSense_A_DeviceMotion.zip")]:
            cols=[f"gyro-{axis}-{i}" for axis in "xyz" for i in range(150)]
            parts=[]
            for split in ["train","validation","test"]:
                with split_file(release,dataset,split) as f:
                    v=pd.read_csv(f,usecols=lambda c:c in cols or c in ["csv","user","window","serial","activity code","index"])
                v["split"]=split
                parts.append(v)
            with ZipFile(DATA/rawfile) as z:
                for rec,sub,raw,ix in source_groups(z,dataset,pd.concat(parts)):
                    for _,row in sub.iterrows():
                        n=int(row["window"])
                        idx=ix[n*150:(n+1)*150]
                        ref=raw[idx]
                        value=row[cols].to_numpy(float).reshape(3,150).T
                        rows.append((dataset,row["split"],rec,int(row["activity code"]),n,
                                     int(row["index"]),idx[0],np.abs(value-ref).max()))
    raw=pd.DataFrame(rows,columns=keys+["index_50hz","source_50hz","error_50hz"])
    paired=raw.merge(audit,on=keys,validate="one_to_one")
    paired.to_csv(HERE/"matched_baseline.csv.gz",index=False)
    for name,sub in paired.groupby("dataset"):
        print(name,len(sub),"all baseline",sum(raw.dataset==name),"all 20Hz",sum(audit.dataset==name),
            "verified 50Hz",(sub.error_50hz<1e-5).sum(),"index correct 50Hz",(sub.index_50hz==sub.source_50hz).sum(),
            "same nominal start",(sub.source_50hz==sub.source_start).sum(),"index correct 20Hz",(sub.released_index==sub.source_start).sum())
