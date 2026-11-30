"""Apply the existing three frozen selection rules and fixed post-HAR-PMD referral policy."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from records import DATA, HERE, records

J=HERE.parents[1]/"journal96"
sys.path[:0] = [str(J),str(J/"har_pmd")]
from evaluate import evaluate
from queue_analysis import run as queue
from defer_low import run as defer


if __name__=="__main__":
    evaluate(records(),HERE/"results")
    queue(HERE/"results",HERE/"queue")
    defer(HERE/"queue")
    audit=[]
    for r in records():
        with np.load(DATA/(r["record"]+".npz")) as z:
            a=z["values"]
            valid=np.isfinite(a[:,:7]).all(axis=1)
            audit.append(dict(record=r["record"],person=r["person"],day=r["day"],position=r["position"],
                              rows=len(a),first_unix_ms=int(a[0,0]),last_unix_ms=int(a[-1,0]),
                              first_six_axis_valid_s=r["t"][valid][0] if valid.any() else np.nan,
                              missing_sensor_rows=int((~valid).sum()),median_dt_ms=np.median(np.diff(a[:,0])),
                              median_gravity=np.nanmedian(np.linalg.norm(a[:,7:],axis=1)),
                              source_bytes=int(z["source_bytes"]),complete_member=bool(z["complete"])))
    pd.DataFrame(audit).to_csv(HERE/"source_audit.csv",index=False)
