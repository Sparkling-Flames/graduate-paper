"""Identify the actual UCI-HAR channels and audit their native scale in a ready-to-use NPY."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"codex7_20261201"))
import waveform
from evaluate import decisions, statistics, G


def labels_and_channel_matches(data, array):
    with ZipFile(data/"UCI-HAR.zip") as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        root = "UCI HAR Dataset/test/"
        people = np.loadtxt(z.open(root+"subject_test.txt"),dtype=int)
        acts = np.loadtxt(z.open(root+"y_test.txt"),dtype=int)
        rows = []
        for name in sorted(p for p in z.namelist() if p.startswith(root+"Inertial Signals/") and p.endswith(".txt")):
            orig = np.loadtxt(z.open(name)).astype(array.dtype)
            assert orig.shape == array.shape[:2]
            choices = (abs(orig[0,:,None]-array[0]).max(axis=0)==0).nonzero()[0]
            assert len(choices)==1, name
            channel = choices.item()
            diff = np.max(abs(orig-array[:,:,channel]),axis=1)
            rows.append({"source":Path(name).name, "channel":channel, "windows":len(diff),
                         "exact_windows":(diff==0).sum(),"max_abs_error":diff.max()})
        found=pd.DataFrame(rows)
        assert len(found)==9 and found.channel.nunique()==9 and found.max_abs_error.max()==0
        found.to_csv(HERE/"uci_channels.csv",index=False)
        by_name=dict(zip(found.source,found.channel))
        order=[by_name[f"{field}_{axis}_test.txt"] for field in ["body_acc","body_gyro","total_acc"] for axis in "xyz"]
        return people, acts, order


def references(data):
    with ZipFile(data/"DAGHAR_standardized_v2.zip") as z, z.open("standardized_view/UCI/train.csv") as f:
        cols=[f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
        x=pd.read_csv(f,usecols=cols)[cols].to_numpy().reshape(-1,6,60)
    zero=x.copy()
    zero[:,:3]-=zero[:,:3].mean(-1,keepdims=True)
    refs=[statistics(v)[:3] for v in (x,zero)]
    assert np.allclose([v[0] for v in refs],[1.3772540103365705,1.3733642313349705])
    feat=waveform.features(x)
    return refs, [waveform.fit([feat],dual) for dual in (False,True)]


def score(data, array):
    array = np.load(array,allow_pickle=False)
    people, acts, order = labels_and_channel_matches(data,array)
    array=array[:,:,order]
    edges=np.flatnonzero(~(array[:-1,64:]==array[1:,:64]).all(axis=(1,2)))+1
    refs, models=references(data)
    rows, inventory=[], []
    for start,end in zip(np.r_[0,edges],np.r_[edges,len(array)]):
        assert len(set(people[start:end]))==1
        record=np.concatenate([array[start],array[start+1:end,64:].reshape(-1,9)]).astype(float)
        inventory.append({"start_row":start,"end_row_exclusive":end,"person":people[start],
                          "duration_seconds":len(record)/50})
        for seconds in [12,24,96]:
            if len(record)<seconds*50:
                continue
            a=record[:seconds*50]
            gravity=np.median(np.linalg.norm(a[:,6:]-a[:,:3],axis=1))
            x=resample_poly(a[:,:6],2,5,axis=0,padtype="line").reshape(-1,60,6).transpose(0,2,1)
            zero=x.copy()
            zero[:,:3]-=zero[:,:3].mean(-1,keepdims=True)
            row={"first_window":start,"seconds":seconds,"person":people[start],"first_activity":acts[start],
                 "median_gravity":gravity,"gravity_correct":gravity<np.sqrt(G)}
            for v,ref,k in zip([x,zero],refs,["ratio","centered_ratio"]):
                options=decisions(v,ref,"g","convert")
                decision=next(d for d in options if d["policy"]=="forced" and d["method"]=="paired_ratio")
                row[k+"_correct"]=decision["right"]
            feat=waveform.features(x)
            for model,dual,label in zip(models,[False,True],["acc_tree","dual_tree"]):
                prob=model.predict_proba(waveform.encode(feat,dual,False))[:,1]
                row[label+"_correct"]=np.median(prob)>.5
            rows.append(row)
    inv=pd.DataFrame(inventory)
    inv.to_csv(HERE/"uci_runs.csv",index=False)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"uci_run_decisions.csv",index=False)
    print(inv.duration_seconds.describe())
    print(df.groupby("seconds").agg(runs=("person","size"),people=("person","nunique"),
        **{c:(c,"sum") for c in df if c.endswith("_correct")}).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("array",type=Path)
    args=parser.parse_args()
    score(args.data,args.array)
