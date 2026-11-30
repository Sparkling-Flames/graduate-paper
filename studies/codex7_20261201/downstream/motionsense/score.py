"""Apply source-only recording decisions to strictly later MotionSense windows."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as pipeline

LABELS = {"sit": 0, "std": 1, "wlk": 2, "ups": 3, "dws": 4}
CHANNELS = [f"{s}.{a}" for s in ("userAcceleration", "rotationRate") for a in "xyz"]


def read_inputs():
    trees = pipeline.frozen_models()
    roster, decisions, inputs, indices = [], [], [], []
    with ZipFile(pipeline.ROOT/"data/MotionSense_A_DeviceMotion.zip") as z:
        for name in sorted(z.namelist()):
            p = Path(name)
            if not name.startswith("A_DeviceMotion_data/") or p.suffix != ".csv":
                continue
            activity = p.parent.name.split("_")[0]
            if activity not in LABELS:
                continue
            df = pd.read_csv(z.open(name))
            raw = df[CHANNELS].to_numpy()
            n = max(0, (len(raw)-4800)//150)
            status = "eligible" if n else "too_short"
            if not np.isfinite(raw).all() or not (np.diff(df.iloc[:,0])==1).all():
                status = "invalid"
            roster.append((name,len(df),activity,status))
            if status != "eligible":
                continue
            def windows(segment):
                return resample_poly(segment,2,5,axis=0,padtype="line").reshape(-1,60,6).transpose(0,2,1)
            first = windows(raw[:4800])
            later = windows(raw[4800:4800+150*n])
            person = int(p.stem.split("_")[1])
            for enc in ("g","SI"):
                incoming = first.copy()
                if enc=="SI":
                    incoming[:,:3]*=pipeline.G
                feat = pipeline.waveform.features(incoming)
                for dual, tree in enumerate(trees):
                    prob = np.median(tree.predict_proba(pipeline.waveform.encode(feat,dual,False))[:,1])
                    decisions.append((name,person,activity,enc,("acc","dual")[dual],prob,prob>.5))
            inputs.append(later)
            indices.extend((name,i,LABELS[activity]) for i in range(n))
    pd.DataFrame(roster,columns=["record","samples","activity","status"]).to_csv(HERE/"inventory.csv",index=False)
    return (pd.DataFrame(decisions,columns="record person activity encoding method p_g convert".split()),
            pd.DataFrame(indices,columns=["record","window_after_opening","truth"]),
            torch.tensor(np.concatenate(inputs),dtype=torch.float32))


def main():
    torch.set_num_threads(3)
    choices, meta, x = read_inputs()
    choices["unit_wrong"] = choices.convert != choices.encoding.eq("g")
    choices.to_csv(HERE/"decisions.csv", index=False)
    outputs = []
    for name in pipeline.hubconf.list_models(dataset="uci"):
        net = pipeline.hubconf.get_model(name,head=True)
        state = torch.load(pipeline.ZOO/(name+"_finetuned.ckpt"),weights_only=True,map_location="cpu")
        net.load_state_dict(state["state_dict"])
        net.eval()
        d = meta.copy()
        v = x.clone()
        with torch.inference_mode():
            for scale in ("g","si","double_si"):
                d[scale] = torch.cat([net(b).argmax(1) for b in v.split(64)]).numpy()
                v[:,:3] *= pipeline.G
        outputs.append(d.assign(model=name))
    df = pd.concat(outputs).merge(choices,on="record")
    g = df.encoding.eq("g")
    df["base"] = np.where(g,df.g,df.si)
    df["auto"] = np.where(df.convert,np.where(g,df.si,df.double_si),df.base)
    df.to_csv(HERE/"windows.csv.gz",index=False)
    df["base_ok"] = df.base.eq(df.truth)
    df["auto_ok"] = df.auto.eq(df.truth)
    df["unit_correct_ok"] = df.si.eq(df.truth)
    df["recovered"] = ~df.base_ok & df.auto_ok
    df["spoiled"] = df.base_ok & ~df.auto_ok
    assert (df.loc[~df.unit_wrong,"auto"]==df.loc[~df.unit_wrong,"si"]).all()
    for extra,file in [([], "scores"),(["person"], "people"),(["activity"], "activities")]:
        table=df.groupby(["encoding","method","model"]+extra).agg(windows=("truth","size"),
          base=("base_ok","sum"),auto=("auto_ok","sum"),known=("unit_correct_ok","sum"),
          recovered=("recovered","sum"),spoiled=("spoiled","sum"))
        assert (table.auto-table.base==table.recovered-table.spoiled).all()
        table.to_csv(HERE/(file+".csv"))


if __name__=="__main__":
    main()
