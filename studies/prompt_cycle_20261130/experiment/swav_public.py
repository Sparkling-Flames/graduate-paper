"""Replay published encoders and the authors' HAPT generator with raw-row provenance."""
from pathlib import Path
import importlib.util
import io
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score,roc_auc_score

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/"data"
PUBLIC=DATA/"SwAV_HAR_public.zip"


def authors_code():
    root=DATA/"swav_source_09cb252"
    with ZipFile(PUBLIC) as z:
        for name in z.namelist():
            suffix=name.split("/",1)[-1]
            if not (suffix.startswith(("src/models/","src/backbones/")) or suffix=="src/datasets/standardize_hapt.py"):
                continue
            if suffix.endswith(".py"):
                dest=root/suffix
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(z.read(name))
    sys.path[:0]=[str(root),str(DATA/"published_encoders/packages")]
    spec=importlib.util.spec_from_file_location("hapt_generator",root/"src/datasets/standardize_hapt.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(gen):
    meta=[]
    arrays=[]
    with ZipFile(DATA/"HAPT_source.zip") as z:
        bounds=np.loadtxt(z.open("RawData/labels.txt"),dtype=int)
        for u in range(22,31):
            for rec in sorted(set(bounds[bounds[:,1]==u,0])):
                pairs=bounds[(bounds[:,1]==u)&(bounds[:,0]==rec)]
                sensor=np.column_stack([np.loadtxt(z.open(f"RawData/{s}_exp{rec:02}_user{u:02}.txt")) for s in ["acc","gyro"]])
                ix=np.concatenate([np.arange(a-1,b) for _,_,_,a,b in pairs])
                labels=np.concatenate([np.full(b-a+1,gen.ACTIVITY_MAP[act]) for _,_,act,a,b in pairs])
                x=sensor[ix]
                x[:,:3]=gen._butter_highpass(x[:,:3],fs=50)
                x=gen._resample(x,50,20)
                y=labels[np.round(np.linspace(0,len(labels)-1,len(x))).astype(int)]
                rows=gen._sliding_window(x,y,size=60,step=60)
                cols=[f"{axis}-{i}" for axis in gen.AXES for i in range(60)]
                for k,row in enumerate(rows):
                    interval=ix[k*150:(k+1)*150]
                    assert len(interval)>=148
                    arrays.append(np.array([row[c] for c in cols],np.float32).reshape(6,60))
                    meta.append([u,rec,k,row["standard activity code"],interval[0],interval[-1],bool(np.all(np.diff(interval)==1))])
    return pd.DataFrame(meta,columns=["user","rec","window","label","raw_start","raw_last","continuous"]),np.stack(arrays)


def infer(name,arr,multiplier):
    from src.models.swav_har import SwAVModel
    from src.backbones.resnet_se5 import ResNetSE5
    with ZipFile(PUBLIC) as z:
        member=next(n for n in z.namelist() if n.endswith(f"/final_{name}/checkpoint.pth.tar"))
        ckpt=torch.load(io.BytesIO(z.read(member)),map_location="cpu",weights_only=True)
    state={k.removeprefix("module."):v for k,v in ckpt["state_dict"].items()}
    model=SwAVModel(ResNetSE5(),output_dim=128,hidden_mlp=256,nmb_prototypes=state["prototypes.weight"].shape[0])
    model.load_state_dict(state,strict=True)
    model.eval()
    x=torch.from_numpy(arr.copy())
    x[:,:3]*=multiplier
    logits=[]
    with torch.inference_mode():
        for batch in x.split(64):
            _,score=model.forward_head(model.forward_backbone(batch))
            logits.append(score.numpy())
    return np.vstack(logits)


def diversity(assign):
    return np.array([np.unique(w:=assign[max(0,i-2):min(len(assign),i+3)]).size/len(w) for i in range(len(assign))])


def contiguous_context(d):
    use=np.zeros(len(d),bool)
    for i in range(2,len(d)-2):
        a=d.iloc[i-2:i+3]
        use[i]=(a.rec.nunique()==1 and a.continuous.all() and np.all(a.raw_start.to_numpy()[1:]==a.raw_last.to_numpy()[:-1]+1))
    return use


def evaluation(meta,logits,name,scale):
    vm=meta.user<=27
    distance=1-logits.max(1)
    v=roc_auc_score(meta.loc[vm,"label"]==6,distance[vm])
    sign=1 if v>=.5 else -1
    d=meta[~vm].reset_index(drop=True).copy()
    dist=distance[~vm]
    lab=logits[~vm].argmax(1)
    y=d.label.to_numpy()==6
    cont=contiguous_context(d)
    same=diversity(lab)
    rows=[]
    def add(method,s,scope,mask,rep=0):
        rows.append((name,scale,method,scope,rep,int(mask.sum()),int(y[mask].sum()),v,sign,
                     roc_auc_score(y[mask],s[mask]),average_precision_score(y[mask],s[mask])))
    all_rows=np.ones(len(y),bool)
    for scope,mask in [("all",all_rows),("five_contiguous",cont),*[(f"person_{u}",(d.user==u).to_numpy()) for u in sorted(d.user.unique())]]:
        for method,s in [("distance",dist),("distance_val_sign",dist*sign),("diversity",same)]:
            add(method,s,scope,mask)
    rng=np.random.default_rng(271)
    for kind,cols in [("shuffle_record",["rec"]),("shuffle_record_and_label",["rec","label"])]:
        groups=d.groupby(cols).indices.values()
        for rep in range(50):
            order=np.arange(len(y))
            for group in groups:
                order[group]=rng.permutation(group)
            # Scores must follow each originating sample back to its test label.
            s=diversity(lab[order])[np.argsort(order)]
            add(kind,s,"all",all_rows,rep)
    d["checkpoint"]=name
    d["acc_scale"]=scale
    d["prototype"]=lab
    d["distance"]=dist
    d["diversity"]=same
    d["five_contiguous"]=cont
    return rows,d


if __name__=="__main__":
    torch.set_num_threads(3)
    gen=authors_code()
    meta,x=prepare(gen)
    rows=[]
    per_window=[]
    for name in ["uci","realworld_waist"]:
        for scale in [1,9.80665]:
            result,win=evaluation(meta,infer(name,x,scale),name,scale)
            rows.extend(result)
            per_window.append(win)
    scores=pd.DataFrame(rows,columns=["checkpoint","acc_scale","score","scope","rep","n","pos","val_distance_auc","val_sign","auc","ap"])
    scores.to_csv(HERE/"swav_scores.csv",index=False)
    pd.concat(per_window).to_csv(HERE/"swav_windows.csv.gz",index=False)
    print(scores.query('scope=="all"').groupby(["checkpoint","acc_scale","score"])[["auc","ap"]].mean().round(3))
