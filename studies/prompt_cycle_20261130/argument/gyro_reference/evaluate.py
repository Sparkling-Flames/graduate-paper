"""Use the previous development split rows verbatim for the locked gyro-reference comparison."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from selector import G,fit_reference,scale_scores

HERE=Path(__file__).resolve().parent
FIRST=HERE.parents[1]/'experiment/unit_choice'
sys.path.insert(0,str(FIRST))
# choose.py imports a different module also named evaluate. Run this script directly.
from choose import EXTERNAL,official,target,roster


def run():
    keys=['domain','condition','person','batch']
    cal=pd.read_csv(FIRST/'calibration_rows.csv.gz',dtype={'person':str})
    baseline=pd.read_csv(FIRST/'decisions.csv',dtype={'person':str}).query("method=='source_RMS'")
    scores=pd.read_csv(FIRST/'candidate_scores.csv',dtype={'person':str})
    ref=fit_reference(official('UCI','train')[1].numpy())
    results=[]
    for domain in ['HAPT',*EXTERNAL]:
        if domain=='HAPT':
            _,x=target(roster(),common_only=False,write_counts=False)
            signals=x.numpy()
        else:
            signals=np.concatenate([official(domain,split)[1].numpy() for split in ('test','validation')])
        for ids,g in cal[cal.domain==domain].groupby(keys):
            rows=g.row.to_numpy()
            assert len(np.unique(rows))==32
            batch=signals[rows].copy()
            if ids[1]=='artificial_g':
                batch[:,:3]*=1/G
            losses=scale_scores(ref,batch)
            chosen=min(losses,key=losses.get)
            results.append(dict(zip(keys,ids),gyro_choice=chosen,loss_1=losses[1],loss_g=losses[G]))
    d=pd.DataFrame(results).merge(baseline[keys+['choice','physical','hits','n']],on=keys,validate='one_to_one')
    d=d.rename(columns={'choice':'rms_choice','hits':'rms_hits'})
    d=d.merge(scores.rename(columns={'candidate':'gyro_choice','hits':'gyro_hits'})[keys+['gyro_choice','gyro_hits']],on=keys+['gyro_choice'],validate='one_to_one')
    assert len(d)==len(baseline)
    d['gyro_correct']=d.gyro_choice==d.physical
    d['rms_correct']=d.rms_choice==d.physical
    d['rescued']=d.gyro_correct&~d.rms_correct
    d['lost']=~d.gyro_correct&d.rms_correct
    def summary(keys):
        return d.groupby(keys).agg(n_batches=('person','size'),gyro_correct=('gyro_correct','sum'),rms_correct=('rms_correct','sum'),rescued=('rescued','sum'),lost=('lost','sum'),gyro_hits=('gyro_hits','sum'),rms_hits=('rms_hits','sum'),n_windows=('n','sum')).reset_index()
    d.to_csv(HERE/'decisions.csv',index=False)
    totals=summary(['batch','condition'])
    totals.to_csv(HERE/'totals.csv',index=False)
    per=summary(['domain','batch','condition'])
    per.to_csv(HERE/'by_domain.csv',index=False)
    print(totals.to_string(index=False))
    print(per.query("batch=='random32'").to_string(index=False))


if __name__=='__main__':
    run()
