"""Independent replication on the annotated turning trials in Figshare 14984667."""
import re
from zipfile import ZipFile
import numpy as np
import pandas as pd
from run import HERE,features,experiment


def records(people):
    result=[]
    with ZipFile(HERE.parents[1]/"data/PDFE_IMU_33413717.zip") as z:
        for name in sorted(z.namelist()):
            m=re.fullmatch(r"IMU/(SUB(\d+)_(\d+))\.txt",name)
            if not m or int(m[2]) not in people:continue
            with z.open(name) as f:
                d=pd.read_csv(f,sep="\t")
            assert d.columns[-1].strip()=="Freezing event [flag]"
            t=d.iloc[:,1].to_numpy(float)
            x=d.iloc[:,2:8].to_numpy(np.float32)
            y=d.iloc[:,8].to_numpy()
            assert np.isfinite(x).all() and np.isin(y,[0,1]).all()
            assert np.allclose(np.diff(t),1/128,atol=3e-6)
            # 60 Hz causal sample-and-hold; event boundaries keep the 128 Hz timebase.
            pick=np.arange(((len(t)-1)*60)//128+1)*128//60
            grid=np.arange(119,len(pick),6)
            result.append(dict(person=int(m[2]),rec=m[1],grid=pick[grid],t=t,sample_dt=1/128,
                        decision_t=t[0]+grid/60,
                        labels=np.array([y.astype(bool)]),x=features(x[pick],grid)))
    assert {r["person"] for r in result}==set(people)
    return result


if __name__=="__main__":
    people=np.random.default_rng(117).permutation(np.arange(1,36))
    experiment(records,people[:12],people[12:18],people[18:],("fog",),HERE/"turning_results")
