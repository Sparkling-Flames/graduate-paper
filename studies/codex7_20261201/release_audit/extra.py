"""Post-primary search for an opposite wrist setting; never change the frozen scores."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
import json
import subprocess
import pandas as pd
from fetch import HERE,fetch

EXTRA={"itsgohtime/Design-Challenge":"b7424080f73fccf3b339d0c41c9169bc2cefbd54",
       "Kevvy404/Golf-Swing-Classification-Using-LSTM":"4e11de0972f48a4a08f10480c34fc4df5c1546d1"}
items=[]
for repo,rev in EXTRA.items():
    tree=json.loads(subprocess.check_output(["gh","api",f"repos/{repo}/git/trees/{rev}?recursive=1"]))["tree"]
    paths={e["path"]:e["sha"] for e in tree}
    for path,blob in paths.items():
        if path.lower().endswith("wristmotion.csv"):
            meta=str(PurePosixPath(path).with_name("Metadata.csv"))
            items.append((repo,rev,path,meta if meta in paths else "",blob))
with ThreadPoolExecutor(8) as pool:
    d=pd.DataFrame(pool.map(fetch,items))
import numpy as np
from fetch import CACHE
def gravity(row):
    if row.status=="ok":
        return np.nanmedian(np.linalg.norm(np.load(CACHE/(row.blob+".npz"))["v"][:,7:10],axis=1))
d["gravity_median"]=d.apply(gravity,axis=1)
d.to_csv(HERE/"additional_sources.csv",index=False)
print(d.groupby(["repo","status"],dropna=False).gravity_median.agg(["size","min","max"]))
