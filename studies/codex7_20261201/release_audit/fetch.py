"""Fetch wrist-only channels at pinned public repository commits. No personal fields exported."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from zipfile import ZipFile
import subprocess

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2]/"data/release_audit"
REPOS = {
    "jeffreyjy/ECE284_final_project":"ea26e339ae72ba5c9b7cae8804522aae4073f5e0",
    "itsgohtime/Activity-1.1":"58b8d2dc18050719716fdc43219bee53f8cb8314",
    "AnshulAgrawal7/ml4b-project":"42474576108d713194f0000e8f7b7929ff59b944",
    "tinawan110/SwimmingData":"d34fe3700055dfc06333339bd68cbc1bd406b888",
}
COLS = ["seconds_elapsed"]+[s+a for s in ("acceleration","rotationRate","gravity") for a in "XYZ"]


def fetch(item):
    repo, rev, path, meta, blob = item
    session = requests.Session()
    session.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
    def read(p):
        r = session.get(f"https://raw.githubusercontent.com/{repo}/{rev}/{quote(p)}",timeout=90)
        r.raise_for_status()
        return BytesIO(r.content)
    status = "ok"
    settings = {}
    if path.endswith(".zip"):
        with ZipFile(read(path)) as z:
            data = pd.read_csv(z.open("WristMotion.csv"))
            meta_data = pd.read_csv(z.open("Metadata.csv"))
    else:
        data = pd.read_csv(read(path))
        meta_data = pd.read_csv(read(meta)) if meta else pd.DataFrame()
    if len(meta_data):
        settings = {c:meta_data[c].iloc[0] for c in ["appVersion","standardisation"] if c in meta_data}
    if all(k in data for k in COLS):
        np.savez_compressed(CACHE/(blob+".npz"),v=data[COLS].to_numpy(dtype=float))
    else:
        status="missing:"+",".join(k for k in COLS if k not in data)
    return dict(repo=repo,commit=rev,path=path,metadata_path=meta,blob=blob,status=status,**settings)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    items=[]
    for repo, rev in REPOS.items():
        import json
        tree=json.loads(subprocess.check_output(["gh","api",f"repos/{repo}/git/trees/{rev}?recursive=1"]))["tree"]
        bypath={e["path"]:e["sha"] for e in tree}
        for path,blob in sorted(bypath.items()):
            zipcase=repo.startswith("jeffreyjy") and path.startswith("applewatch_data/") and path.endswith(".zip")
            if not zipcase and not path.lower().endswith("wristmotion.csv"):
                continue
            meta=str(PurePosixPath(path).with_name("Metadata.csv"))
            items.append((repo,rev,path,meta if meta in bypath else "",blob))
    with ThreadPoolExecutor(8) as pool:
        table=pd.DataFrame(pool.map(fetch,items))
    table.to_csv(HERE/"source_files.csv",index=False)
    print(table.groupby(["repo","status"]).size())


if __name__=="__main__":
    main()
