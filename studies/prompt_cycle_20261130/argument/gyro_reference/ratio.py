"""Fixed sensor ratio and single source-slope controls on identical batches."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from selector import G,_log_rms,fit_reference,choose_ratio

HERE=Path(__file__).resolve().parent
CYCLE=HERE.parents[1]
FIRST=CYCLE/'experiment/unit_choice'
HHAR=CYCLE/'design/hhar_external'
sys.path.insert(0,str(FIRST))
from choose import EXTERNAL,official,target,roster


def batches():
    cal=pd.read_csv(FIRST/'calibration_rows.csv.gz',dtype={'person':str})
    for domain in ['HAPT',*EXTERNAL]:
        if domain=='HAPT':
            x=target(roster(),common_only=False,write_counts=False)[1].numpy()
        else:
            x=np.concatenate([official(domain,split)[1].numpy() for split in ('test','validation')])
        for (cond,person,batch),g in cal[cal.domain==domain].groupby(['condition','person','batch']):
            yield domain,cond,person,'none',batch,x[g.row.to_numpy()].copy()
    meta=pd.read_csv(HHAR/'windows.csv.gz')
    x=np.load(HHAR/'windows.npz')['x']
    for batch in ('first32','random32'):
        for (user,device),g in meta[meta[batch]].groupby(['user','device']):
            for condition in ['native_SI','artificial_g']:
                yield 'HHAR',condition,user,device,batch,x[g.row.to_numpy()].copy()


def run():
    a,g=fit_reference(official('UCI','train')[1].numpy())
    fitted=float(np.cov(a,g,ddof=0)[0,1]/g.var())
    print('fitted slope',fitted)
    models={name:(b,np.median(a-b*g)) for name,b in [('ratio',1.),('source_slope',fitted)]}
    rows=[]
    for domain,cond,person,device,batch,windows in batches():
        assert len(windows)==32
        if cond=='artificial_g':
            windows[:,:3]*=1/G
        acc,gyro=_log_rms(windows)
        for name,(b,intercept) in models.items():
            delta=np.median(acc-b*gyro)-intercept
            chosen=min((1,G),key=lambda f:abs(delta+np.log(f)))
            if name=='ratio':
                assert chosen==choose_ratio(intercept,windows)
            rows.append((domain,cond,person,device,batch,name,b,intercept,delta,chosen,chosen==(1 if cond=='native_SI' else G)))
    cols=['domain','condition','person','device','batch','method','slope','intercept','residual','chosen','correct']
    d=pd.DataFrame(rows,columns=cols)
    first=pd.read_csv(HERE/'decisions.csv',dtype={'person':str}).rename(columns={'gyro_correct':'correct','gyro_choice':'chosen'})
    first['device']='none'
    h=pd.read_csv(HHAR/'decisions.csv').query("method=='gyro_64'").rename(columns={'user':'person'})
    h['domain']='HHAR'
    existing=pd.concat([first,h],ignore_index=True)
    existing['method']='gyro_64'
    keys=['domain','condition','person','device','batch']
    assert len(existing.merge(d[d.method=='ratio'],on=keys,validate='one_to_one'))==len(existing)==len(d)//2
    all_scores=pd.concat([d,existing[keys+['method','chosen','correct']]],ignore_index=True)
    all_scores.to_csv(HERE/'ratio_decisions.csv',index=False)
    grouped=all_scores.assign(population=np.where(all_scores.domain=='HHAR','HHAR','development')).groupby(['population','batch','condition','method']).correct.agg(['sum','size']).reset_index()
    grouped.to_csv(HERE/'ratio_scores.csv',index=False)
    print(grouped.pivot_table(index=['population','batch','condition'],columns='method',values='sum').to_string())


if __name__=='__main__':
    run()
