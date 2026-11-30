"""Post-hoc test for brief timestamp reversals and ties in the OxIOD public CSVs."""
from pathlib import Path
import sys

import numpy as np
from records import records as raw_records

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluate import evaluate
from compare import compare


def reorder(t, x):
    # Keep genuine gaps and reversals over 30 ms as separate blocks. Never cross files.
    dt=np.diff(t)
    cuts=np.flatnonzero((dt<-.0300001)|(dt>.1500001)|~np.isfinite(dt))+1
    aligned=[]
    for rows in np.split(np.arange(len(t)),cuts):
        if not len(rows):
            continue
        # A long backward drift in many small steps is also ambiguous.
        unsupported=np.maximum.accumulate(t[rows])-t[rows]>.0300001
        for block in np.split(rows,np.flatnonzero(unsupported)):
            if not len(block):
                continue
            ix=block[np.argsort(t[block],kind="stable")]
            times,first,count=np.unique(t[ix],return_index=True,return_counts=True)
            values=np.add.reduceat(x[ix],first,axis=0)/count[:,None]
            aligned.append(np.column_stack([times,values]))
            aligned.append(np.full((1,7),np.nan))
    stream=np.vstack(aligned[:-1])
    return stream[:,0],stream[:,1:4],stream[:,4:]


def records():
    for r in raw_records():
        t,a,g=reorder(r["t"],np.column_stack([r["acc"],r["gyro"]]))
        yield dict(r,t=t,acc=a,gyro=g)


if __name__=="__main__":
    out=HERE.parent/"oxiod_clock_sensitivity"
    evaluate(records(),out)
    compare(out)
