"""Generate paired input statistics from the public HAR-PMD 96-second recordings."""
import argparse
import importlib.util
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOURNAL=ROOT/"studies/journal96"
sys.path.insert(0,str(JOURNAL))
import evaluate
from review_controls import statistics
from selector import G


def module(path):
    spec=importlib.util.spec_from_file_location(path.parent.name+"_module",path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prepare(expansion):
    cols=[f"{s}-{a}-{i}" for s in ("accel","gyro") for a in "xyz" for i in range(60)]
    with ZipFile(ROOT/"data/DAGHAR_standardized_v2.zip") as z:
        x=pd.read_csv(z.open("standardized_view/UCI/train.csv"),usecols=cols)[cols].to_numpy().reshape(-1,6,60)
    assert len(x)==2420
    x[:,:3]-=x[:,:3].mean(axis=2,keepdims=True)
    ref=statistics(x)[:3]
    old=pd.read_csv(JOURNAL/"har_pmd/results/decisions.csv").query("policy=='forced' and method=='paired_ratio' and encoding=='SI'").set_index('record')
    group=module(JOURNAL/"har_pmd/records.py")
    rows=[]
    for record in group.records():
        if record["record"] not in old.index:
            continue
        batch,_,_=evaluate.opening(record)
        assert batch is not None and abs(statistics(batch)[0]-old.loc[record["record"],"stat"])<1e-10
        batch[:,:3]-=batch[:,:3].mean(axis=2,keepdims=True)
        for enc,mult in (("SI",1),("g",1/G)):
            y=batch.copy()
            y[:,:3]*=mult
            for d in evaluate.decisions(y,ref,enc,""):
                if d["method"] in ("paired_ratio","separate_medians") and d["policy"]=="forced":
                    rows.append(dict(record=record["record"],**{k:d[k] for k in ("encoding","method","stat","source_ref","distance","agree_subgroups","choice")}))
    result=pd.DataFrame(rows)
    cloud=pd.read_csv(expansion/"raw_mechanism/decisions.csv.gz").query("view=='window_demean' and duration_s==96 and policy=='forced' and method in ['paired_ratio','separate_medians']")
    check=cloud.merge(result,on=["record","encoding","method"],validate="one_to_one",suffixes=("_arch","_new"))
    assert len(result)==1308*4 and len(check)==216*4
    for col in ("stat","source_ref","distance","agree_subgroups"):
        assert np.allclose(check[col+"_arch"],check[col+"_new"],rtol=0,atol=1e-10),col
    assert check.choice_arch.eq(check.choice_new).all()
    result.to_csv(HERE/"centered_features.csv.gz",index=False)
    print(f"validated {len(old)} original records and {len(check)} archived centered decisions",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--expansion",type=Path,default=ROOT/"studies/journal_expansion_20261201")
    prepare(ap.parse_args().expansion)
