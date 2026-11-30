"""Evaluate the released Table III UCI weights; data and dependencies stay outside this folder."""
from pathlib import Path
from zipfile import ZipFile
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ZOO = ROOT / "data/published_encoders"
sys.path.insert(0, str(ZOO / "packages"))
sys.path.insert(0, str(ZOO))
# The wheel eagerly imports image segmentation and pretraining-only networks in
# these package initializers. Leave all model and transform submodules unmodified.
for package in ["minerva.models.nets","minerva.models.ssl","minerva.transforms"]:
    namespace = ModuleType(package)
    namespace.__path__ = [str(ZOO / "packages" / Path(*package.split(".")))]
    sys.modules[package] = namespace
import hubconf


def inputs():
    with ZipFile(ROOT / "data/DAGHAR_standardized_v2.zip") as z:
        with z.open("standardized_view/UCI/test.csv") as f:
            d = pd.read_csv(f)
    cols = [f"{kind}-{axis}-{i}" for kind in ["accel","gyro"] for axis in "xyz" for i in range(60)]
    assert cols == [c for c in d if c in cols]
    x = torch.tensor(d[cols].to_numpy(np.float32)).reshape(-1,6,60)
    ren = {"activity code":"activity", "standard activity code":"truth"}
    meta = d[["user","serial","activity code","window","standard activity code"]].rename(columns=ren)
    m = pd.read_csv(ROOT/"experiments/recording_provenance/source_windows_v2.csv.gz")
    m = m[(m.dataset=="UCI") & (m.split=="test")].copy()
    m["serial"] = m.record.str.extract(r"exp(\d+)").astype(int)
    keys = ["user","serial","activity","window"]
    meta = meta.merge(m[keys+["pieces"]],on=keys,how="left",validate="one_to_one")
    assert len(meta)==690 and (meta.pieces==1).sum()==600 and (meta.pieces==2).sum()==90
    return meta, x


def run():
    torch.set_num_threads(4)
    d,x = inputs()
    for name,info in hubconf.list_models(dataset="uci").items():
        model = hubconf.get_model(name,head=True)
        path = ZOO / (name+"_finetuned.ckpt")
        state = torch.load(path,weights_only=True,map_location="cpu")
        model.load_state_dict(state["state_dict"],strict=True)
        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(v).argmax(1) for v in x.split(64)]).numpy()
        d[name] = pred
        print(name,"paper",info["accuracy"],"observed",np.mean(pred==d.truth)*100,flush=True)
        assert abs(round(np.mean(pred==d.truth)*100,1)-info["accuracy"])<0.11
    assert len(hubconf.list_models(dataset="uci"))==6
    d.to_csv(HERE/"published_predictions.csv",index=False)
    return d


def compare(d):
    names=[c for c in d if c.endswith("_uci")]
    correct=d[names].eq(d.truth,axis=0).to_numpy().astype(int)
    cut=d.pieces.to_numpy()>1
    all_n=correct.sum(0)
    kept=correct[~cut].sum(0)
    print(pd.DataFrame({"name":names,"all":all_n,"continuous":kept,"stitched":all_n-kept}))
    rng=np.random.default_rng(1130)
    simulated=np.tile(all_n,(5000,1))
    standardized=np.zeros(len(names))
    for _,g in d.groupby(["user","truth"]):
        ids=g.index.to_numpy()
        n=cut[ids].sum()
        assert np.any(~cut[ids])
        standardized+=len(ids)/len(d)*correct[ids[~cut[ids]]].mean(0)
        if n:
            selection=np.argpartition(rng.random((5000,len(ids))),n-1,axis=1)[:,:n]
            simulated-=correct[ids][selection].sum(1)
    for i,name in enumerate(names):
        print(name,"standardized",standardized[i],"random best inclusively",
              np.mean(simulated[:,i]==simulated.max(1)),"kept count quantiles",np.quantile(simulated[:,i],[.025,.975]))
    base=np.argmax(all_n)
    new=np.argmax(kept)
    print("best indices",base,new)
    for i in range(len(names)):
        delta=simulated[:,base]-simulated[:,i]
        print("original leader minus",names[i],"observed",kept[base]-kept[i],
              "count interval",np.quantile(delta,[.025,.975]))
    for uid,g in d.groupby("user"):
        keep=(d.user!=uid)&~cut
        n=correct[keep].sum(0)
        print("omit",uid,[names[i] for i in np.flatnonzero(n==n.max())])
    pd.DataFrame({"model":names,"correct_690":all_n,"correct_600":kept,
        "correct_90":all_n-kept,"standardized_continuous_accuracy":standardized,
        "stratified_deletion_p_best_including_ties":(simulated==simulated.max(1,keepdims=True)).mean(0)}).to_csv(HERE/"published_scores.csv",index=False)


if __name__=="__main__":
    compare(run())
