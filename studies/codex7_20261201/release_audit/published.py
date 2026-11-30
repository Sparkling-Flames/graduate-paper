"""Same recordings and samples, two independent public releases, no injected scaling."""
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from score import prior, score, source, HERE

DATA=prior.ROOT/"data"


def main():
    ref,_=source()
    trees=prior.frozen_models()
    cols=[f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
    rawcols=[s+"."+a for s in ("userAcceleration","rotationRate") for a in "xyz"]
    pairs,versions=[],[]
    with ZipFile(DATA/"DAGHAR_standardized_v2.zip") as v2, ZipFile(DATA/"DAGHAR_standardized_v1.zip") as v1:
        for split in ("train","validation","test"):
            p=f"MotionSense/{split}.csv"
            a,b=v1.read(p),v2.read("standardized_view/"+p)
            versions.append(dict(split=split,same_bytes=a==b,bytes_v1=len(a),bytes_v2=len(b)))
        d=pd.read_csv(v2.open("standardized_view/MotionSense/test.csv"))
    assert not d.duplicated(["csv","window"]).any()
    with ZipFile(DATA/"MotionSense_A_DeviceMotion.zip") as z:
        for name,g in d.groupby("csv"):
            raw=pd.read_csv(z.open("A_DeviceMotion_data/"+name),usecols=rawcols)[rawcols].to_numpy()
            transformed=resample_poly(raw,2,5,axis=0,padtype="mean")
            indices=g.window.to_numpy()[:,None]*60+np.arange(60)
            native=transformed[indices].transpose(0,2,1)
            published=g[cols].to_numpy().reshape(-1,6,60)
            residual=np.max(np.abs(native[:,3:]-published[:,3:]))
            assert residual<1e-5
            for origin,x in [("MotionSense",native),("DAGHAR",published)]:
                pairs.append(dict(record=name,person=int(g.user.iloc[0]),release=origin,windows=len(g),
                                  gyro_max_abs_difference=residual,**score(x,ref,trees)))
    result=pd.DataFrame(pairs)
    result["truth"]=result.release.map({"MotionSense":"g","DAGHAR":"SI"})
    result.to_csv(HERE/"published_pairs.csv",index=False)
    pd.DataFrame(versions).to_csv(HERE/"daghar_versions.csv",index=False)
    for origin,g in result.groupby("release"):
        print(origin,len(g),g.windows.sum(),g.person.nunique(),g[["paired","separate","q75","acc","dual"]].ne(g.truth.eq("g"),axis=0).sum().to_dict())


if __name__=="__main__":
    main()
