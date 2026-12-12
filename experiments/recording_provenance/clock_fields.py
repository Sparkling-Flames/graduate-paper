"""Compare explicit start timestamps for waveform-matched native and 20 Hz windows."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from hhar import HERE, DATA
from lineage import split_file

KEY=["user","activity code","window"]
CLOCK=["gyro-start-time","accel-start-time"]


def read_view(archive,domain,split,width):
    cols=[f"gyro-{axis}-{i}" for axis in "xyz" for i in range(width)]
    with split_file(archive,domain,split) as f:
        d=pd.read_csv(f,usecols=KEY+CLOCK+cols)
    d=d.set_index(KEY,verify_integrity=True).sort_index()
    return d[CLOCK],d[cols].to_numpy().reshape(len(d),3,width)


if __name__=="__main__":
    result=[]
    with ZipFile(DATA/"DAGHAR_baseline.zip") as base, ZipFile(DATA/"DAGHAR_standardized_v2.zip") as standard:
        for domain in ["RealWorld_thigh","RealWorld_waist"]:
            for split in ["train","validation","test"]:
                b,raw=read_view(base,domain,split,150)
                s,published=read_view(standard,domain,split,60)
                idx=b.index.intersection(s.index)
                native=raw[b.index.get_indexer(idx)]
                target=published[s.index.get_indexer(idx),:,12:-12]
                # Cropping removes circular roll and FIR boundary effects for these five shifts.
                shifts=np.arange(-2,3)
                errors=[]
                for offset in shifts:
                    rebuilt=resample_poly(np.roll(native,-offset,axis=2),2,5,axis=2,padtype="mean")
                    errors.append(np.abs(rebuilt[:,:,12:-12]-target).max(axis=(1,2)))
                errors=np.stack(errors)
                error=np.min(errors,axis=0)
                v=(b.loc[idx]-s.loc[idx])/1000
                v["native_gyro_start_ms"]=b.loc[idx,"gyro-start-time"]
                v["standard_gyro_start_ms"]=s.loc[idx,"gyro-start-time"]
                v["max_interior_error"]=error
                v["error_zero_shift"]=errors[2]
                v["best_shift_50hz_samples"]=shifts[errors.argmin(0)]
                v["domain"]=domain
                v["split"]=split
                v["n_native_partition"]=len(b)
                v["n_standard_partition"]=len(s)
                result.append(v.reset_index())
    out=pd.concat(result)
    out.to_csv(HERE/"paired_clock_fields.csv.gz",index=False)
    print("Common keys",out.groupby("domain").size())
    print(out[out.max_interior_error<1e-5].groupby("domain").agg(matched=("window","size"),
        gyro_median_sec=("gyro-start-time","median"),over_3s=("gyro-start-time",lambda v:(abs(v)>=3).sum())))
