"""Keep both source marginals unchanged while breaking cross-sensor pairing."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from selector import G,fit_reference,_log_rms

HERE=Path(__file__).resolve().parent
FIRST=HERE.parents[1]/'experiment/unit_choice'
sys.path.insert(0,str(FIRST))
from choose import EXTERNAL,official,target,roster


def run():
    ref_acc,ref_gyro=fit_reference(official('UCI','train')[1].numpy())
    cal=pd.read_csv(FIRST/'calibration_rows.csv.gz',dtype={'person':str}).query("batch=='random32'")
    picked=[]
    keys=['domain','condition','person','batch']
    for domain in ['HAPT',*EXTERNAL]:
        if domain=='HAPT':
            x=target(roster(),common_only=False,write_counts=False)[1].numpy()
        else:
            x=official(domain)[1].numpy()  # random32 rows come only from the test block
        for ids,g in cal[cal.domain==domain].groupby(keys):
            batch=x[g.row].copy()
            if ids[1]=='artificial_g':
                batch[:,:3]*=1/G
            a,v=_log_rms(batch)
            near=np.stack([np.argsort(abs(ref_gyro-t),kind='stable')[:64] for t in v])
            picked.append((ids,a,near))
    out=[]
    for seed in range(51):
        perm=ref_acc if seed==0 else np.random.default_rng(seed).permutation(ref_acc)
        for ids,a,near in picked:
            residual=np.median(a-np.median(perm[near],axis=1))
            scale=min([1,G],key=lambda f:abs(residual+np.log(f)))
            out.append(dict(zip(keys,ids),seed=seed,choice=scale,correct=scale==(1 if ids[1]=='native_SI' else G)))
    d=pd.DataFrame(out)
    main=pd.read_csv(HERE/'decisions.csv',dtype={'person':str}).query("batch=='random32'")
    verified=d[d.seed==0].merge(main[keys+['gyro_choice']],on=keys,validate='one_to_one')
    assert len(verified)==len(main) and (verified.choice==verified.gyro_choice).all()
    d.to_csv(HERE/'shuffle_decisions.csv.gz',index=False)
    sums=d.groupby(['condition','seed']).correct.sum().reset_index()
    sums.to_csv(HERE/'shuffle_scores.csv',index=False)
    print(sums[sums.seed>0].groupby('condition').correct.agg(['min','median','mean','max']))


if __name__=='__main__':
    run()
