"""Diagnose the clock exclusions without altering the prespecified analysis."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import pandas as pd
from extract import DATA,HERE,spool,DTYPE,MAX_GAP

rows=[]
with TemporaryDirectory() as tmp, ZipFile(DATA/"HHAR_activity.zip") as z:
    tmp=Path(tmp)
    for k in ("accelerometer","gyroscope"):
        pairs=spool(z,tmp,k)
        for (u,d),n in pairs.items():
            a=np.fromfile(tmp/f"{k}_{u}_{d}.bin",dtype=DTYPE)
            dt=np.diff(a["t"])
            dup=dt==0
            neg=-dt[dt<0]
            gap=dt[dt>MAX_GAP]
            same=(a["v"][1:][dup]==a["v"][:-1][dup]).all(axis=1)
            rows.append((k,u,d,n,dup.sum(),same.sum(),len(neg),len(gap),
                         np.median(neg)*1e-6 if len(neg) else 0,
                         np.max(neg)*1e-6 if len(neg) else 0,
                         np.median(gap)*1e-6 if len(gap) else 0))
d=pd.DataFrame(rows,columns=["sensor","user","device","rows","duplicate_t","duplicate_t_and_v","backwards","gap_over150ms","backward_median_ms","backward_max_ms","gap_median_ms"])
d.to_csv(HERE/"clock_diagnostics.csv",index=False)
print(d.groupby(["device","sensor"])[["rows","duplicate_t","duplicate_t_and_v","backwards","gap_over150ms"]].sum().to_string())
