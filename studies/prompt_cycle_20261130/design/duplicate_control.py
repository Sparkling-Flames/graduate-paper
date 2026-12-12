"""Blind equality test over three-axis gyro waves and explicit opposite-label twins."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from wisdm_clock import HERE,DATA

records=[]
twins=[]
for file in ["DAGHAR_baseline.zip","DAGHAR_standardized_v2.zip"]:
    with ZipFile(DATA/file) as archive:
        names=[name for name in archive.namelist() if name.endswith(".csv") and not name.startswith("__MACOSX")]
        for domain in sorted({name.split("/")[-2] for name in names}):
            parts=[]
            for name in names:
                if name.split("/")[-2]!=domain:
                    continue
                with archive.open(name) as f:
                    df=pd.read_csv(f,usecols=lambda c:c.startswith("gyro-") and c.rsplit("-",1)[-1].isdigit() or c in ("activity code","standard activity code","user","window"))
                df["split"]=name.split("/")[-1].split(".")[0]
                parts.append(df)
            df=pd.concat(parts,ignore_index=True)
            cols=[c for c in df if c.startswith("gyro-") and c.rsplit("-",1)[-1].isdigit()]
            vals=np.ascontiguousarray(df[cols].to_numpy(),dtype=np.float64)
            unique,code,count=np.unique(vals,axis=0,return_inverse=True,return_counts=True)
            conflicts=0
            for k in np.where(count>1)[0]:
                g=df.iloc[np.flatnonzero(code==k)]
                if g["standard activity code"].nunique()<=1:
                    continue
                conflicts+=1
                for i,row in g.iterrows():
                    twins.append((file,domain,k,row["user"],row["split"],row["activity code"],row["window"]))
            records.append((file,domain,len(df),len(cols),len(unique),conflicts))
summary=pd.DataFrame(records,columns=["archive","domain","windows","gyro_values","distinct","conflicting_groups"])
summary.to_csv(HERE/"duplicate_scan.csv",index=False)
print(summary.to_string(index=False))
pd.DataFrame(twins,columns=["archive","domain","group","user","split","activity","window"]).to_csv(HERE/"conflicting_windows.csv",index=False)
