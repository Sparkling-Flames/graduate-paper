"""Eight-way cross-body retrieval with true timing known only to the evaluator."""
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def windows(raw, hz, time_scale):
    out = {}
    length = 5*hz
    for start in range(0,len(raw)-length+1,length):
        chunk = raw[start:start+length]
        t, label = chunk[:,0]*time_scale, chunk[:,1]
        if label[0] == 0 or not np.all(label==label[0]) or np.any(np.abs(np.diff(t)-1/hz)>.002):
            continue
        v = chunk[:,2:].copy()
        for col in v.T:
            ok = np.flatnonzero(np.isfinite(col))
            if len(ok)<2 or ok[0]!=0 or ok[-1]!=length-1 or np.diff(ok).max() > .1*hz+1:
                break
            col[:] = np.interp(np.arange(length),ok,col[ok])
        else:
            pair = np.linalg.norm(v.reshape(length,2,3),axis=2)
            grid = np.arange(100)/20
            pair = np.stack([np.interp(grid,np.arange(length)/hz,c) for c in pair.T])
            out.setdefault(int(label[0]),[]).append((start,pair))
    return out


def cosine(a,b):
    a = a-a.mean(1,keepdims=True)
    b = b-b.mean(1,keepdims=True)
    return (a@b.T) / np.maximum(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1),1e-12)


def choose(s):
    # Fractional credit prevents stable input order from rewarding exact ties.
    top=s==s.max(1,keepdims=True)
    return top/top.sum(1,keepdims=True)


def run():
    rng = np.random.default_rng(271)
    rows = []
    for name, file, path, rate, scale, cols in [
        ("PAMAP2","PAMAP2_Dataset.zip","PAMAP2_Dataset/Protocol/",100,1,[0,1,21,22,23,38,39,40]),
        ("Daphnet","Daphnet.zip","dataset_fog_release/dataset/",64,.001,[0,10,1,2,3,7,8,9])]:
        with ZipFile(DATA/file) as archive:
            for member in sorted(archive.namelist()):
                if not member.startswith(path) or not member.endswith((".txt",".dat")):
                    continue
                rec = Path(member).stem
                user = re.search(r"(\d+)",rec).group(1)
                with archive.open(member) as f:
                    # pandas preserves file order for usecols; restore explicit canonical order.
                    raw = pd.read_csv(f,sep=r"\s+",header=None,usecols=cols)[cols].to_numpy()
                for act, pool in windows(raw,rate,scale).items():
                    for j in range(0,len(pool)-7,8):
                        group=pool[j:j+8]
                        a,b=np.stack([w for _,w in group],axis=1)
                        shape=np.maximum.reduce([np.abs(cosine(a[:,5:95], b[:,5+k:95+k])) for k in range(-5,6)])
                        amp=-np.abs(a.std(1)[:,None]-b.std(1))
                        perm=rng.permutation(8)
                        for method,score in [("shape",shape),("amplitude",amp),("permuted_truth",shape[:,perm])]:
                            credit=choose(score).diagonal()
                            for (offset,_),hit in zip(group,credit):
                                rows.append((name,user,rec,act,offset,method,hit))
    return pd.DataFrame(rows,columns=["dataset","subject","record","class","start_sample","method","hit"])


if __name__=="__main__":
    d=run()
    d.to_csv(HERE/"synchronous_retrieval.csv.gz",index=False)
    print(d.groupby(["dataset","method"]).hit.agg(["count","mean"]))
