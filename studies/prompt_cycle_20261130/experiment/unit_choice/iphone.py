"""Replay unit selectors on native iPhone linear acceleration in previously unused calibration subjects."""
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import torch

from choose import DATA, G, HERE, classifier, energy, features_by_scale, official
from relative import relative_loss
sys.path.insert(0,str(HERE.parents[1]/"argument/gyro_reference"))
from selector import fit_reference, scale_scores


def main():
    torch.set_num_threads(3)
    people = set(official("MotionSense","train")[0].subject)
    assert all(people.isdisjoint(official("MotionSense",split)[0].subject) for split in ["test","validation"])
    _, src = official("UCI","train")
    ref = fit_reference(src.numpy())
    ref_rms = energy(src)
    ratio = np.median(ref[0] - ref[1])
    model, layer = classifier()
    ref_sd = (layer.running_var + 1e-5).sqrt()
    observations, selected, activity_stress = [], [], []
    cols = [f"{field}.{ax}" for field in ["userAcceleration","rotationRate","gravity"] for ax in "xyz"]
    with ZipFile(DATA / "MotionSense_A_DeviceMotion.zip") as z:
        for person in sorted(people):
            windows, gravity, keys = [], [], []
            for filename in sorted(z.namelist()):
                hit = re.fullmatch(r"A_DeviceMotion_data/([^/]+)/sub_(\d+)\.csv",filename)
                if not hit or int(hit[2]) != person:
                    continue
                frame = pd.read_csv(z.open(filename),usecols=cols)
                x = resample_poly(frame[cols].to_numpy(),2,5,axis=0)
                assert np.isfinite(x).all()
                all_w = x[:len(x)//60*60].reshape(-1,60,9)[1:-1]
                windows.extend(all_w[:,:,:6].transpose(0,2,1))
                gravity.extend(np.median(np.linalg.norm(all_w[:,:,6:],axis=2),axis=1))
                keys.extend((filename,i+1) for i in range(len(all_w)))
            ids = np.random.default_rng(271).choice(len(windows),32,replace=False)
            activity = np.array([Path(k[0]).parent.name.split("_")[0] for k in keys])
            all_x = np.stack(windows)
            for label in np.unique(activity):
                available = np.flatnonzero(activity == label)
                if len(available) < 32:
                    continue
                subset = np.random.default_rng(271).choice(available,32,replace=False)
                a,g = fit_reference(all_x[subset])
                for condition,initial,correct in [("native_g",1,G),("converted_SI",G,1)]:
                    incoming_ratio = np.median(a-g) + np.log(initial)
                    scale = min((1,G),key=lambda f:abs(incoming_ratio+np.log(f)-ratio))
                    activity_stress.append((person,label,len(available),condition,np.exp(incoming_ratio),scale,scale==correct))
            selected.extend((person,*keys[i]) for i in ids)
            batch = torch.tensor(np.stack(windows)[ids],dtype=torch.float32)
            grav = np.asarray(gravity)[ids]
            quiet = batch[:,3:].square().mean((1,2)).numpy().argsort()[:8]
            for condition,initial,correct in [("native_g",1,G),("converted_SI",G,1)]:
                received = batch.clone()
                received[:,:3] *= initial
                gyro_loss = scale_scores(ref,received.numpy())
                scores = {}
                for factor in [1,G]:
                    x = received.clone()
                    x[:,:3] *= factor
                    a,g = fit_reference(x.numpy())
                    m,sq,_,_ = features_by_scale(model,layer,x)
                    mean=m.mean(0)
                    sd=((sq.mean(0)-mean.square()).clamp_min(0)+1e-5).sqrt()
                    scores[factor] = {
                        "gyro_64":gyro_loss[factor], "fixed_ratio":abs(np.median(a-g)-ratio),
                        "source_RMS":abs(np.log(energy(x)/ref_rms)),
                        "absolute_BN":(((mean-layer.running_mean).abs()/ref_sd).mean()+(sd.log()-ref_sd.log()).abs().mean()).item(),
                        "relative_BN":relative_loss(sd,ref_sd).item(),
                        "gravity":abs(np.log(np.median(grav[quiet])*initial*factor/G)),
                    }
                for method in scores[1]:
                    pick=min(scores,key=lambda f:scores[f][method])
                    observations.append((person,condition,method,pick,correct,pick==correct,scores[1][method],scores[G][method]))
    df=pd.DataFrame(observations,columns=["person","condition","method","choice","physical","correct","loss_1","loss_G"])
    df.to_csv(HERE/"iphone_decisions.csv",index=False)
    pd.DataFrame(selected,columns=["person","file","window"]).to_csv(HERE/"iphone_windows.csv",index=False)
    pd.DataFrame(activity_stress,columns=["person","activity","available","condition","received_ratio","choice","correct"]).to_csv(HERE/"iphone_single_activity.csv",index=False)
    print(df.groupby(["method","condition"]).correct.agg(["sum","size"]))


if __name__=="__main__":
    with torch.inference_mode():
        main()
