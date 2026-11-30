"""Fixed-count source-conditioned exception review; a record is submitted only once."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
NATIVE={'HAR-PMD':'SI','OxIOD':'g','RIDI':'SI'}
RATES=(0,.01,.05,.20)
BUDGETS=(.01,.05,.10,4/17)
METHODS=('acc_w1','paired_w1')
REPS=500


def count(rate,n):
    return max(1,int(np.floor(rate*n+.5))) if rate else 0


def load():
    data=pd.read_csv(HERE.parent/'02/results.csv.gz',dtype={'person':str})
    return data[(data.seconds==96)&data.method.isin(METHODS)].copy()


def inputs(d,dataset):
    native=NATIVE[dataset]
    d=d[d.dataset==dataset].copy()
    # What cost does the received waveform assign to the source-declared convention?
    # The signs depend only on the known native convention; encoding is used to build worlds.
    sign=1 if native=='SI' else -1
    d['score']=np.round(sign*(d.keep_loss-d.convert_loss),10)
    d['is_flipped']=d.encoding!=native
    recs=sorted(d.record.unique())
    arrays={}
    for (m,w),g in d.groupby(['method','is_flipped']):
        g=g.set_index('record').loc[recs]
        assert len(g)==len(recs) and g.index.is_unique
        arrays[m,w]=g.score.to_numpy()
    info=d.drop_duplicates('record').set_index('record').loc[recs]
    return info,arrays


def simulate():
    d=load(); rows=[]; exemplars=[]
    for number,dataset in enumerate(NATIVE):
        info,arr=inputs(d,dataset); n=len(info)
        for rep in range(REPS):
            rng=np.random.default_rng([271,number,rep]); draw=rng.permutation(n); ticket=rng.permutation(n)
            for rate in RATES:
                f=count(rate,n); mask=np.zeros(n,bool); mask[draw[:f]]=True
                ranks={'random':np.argsort(ticket)}
                for m in METHODS:
                    scores=np.where(mask,arr[m,True],arr[m,False]); ranks[m]=np.lexsort((ticket,-scores))
                for budget in BUDGETS:
                    k=count(budget,n)
                    for m,order in ranks.items():
                        hits=mask[order[:k]].sum()
                        rows.append((dataset,NATIVE[dataset],n,rate,f,budget,k,rep,m,hits,f-hits,k-hits))
                    if rep==0 and rate==.05 and budget==.05:
                        for j in np.flatnonzero(mask):
                            exemplars.append((dataset,info.index[j],info.person.iloc[j],info.low_motion.iloc[j],k,*[int(np.where(ranks[m]==j)[0][0]+1) for m in ['random',*METHODS]]))
    out=pd.DataFrame(rows,columns=['dataset','native','files','rate','exceptions','budget','reviews','rep','method','hits','missed','unnecessary'])
    out.to_csv(HERE/'mixed_trials.csv.gz',index=False)
    cols=['dataset','native','files','rate','exceptions','budget','reviews','method']
    sums=out.groupby(cols).agg(mean_hits=('hits','mean'),mean_missed=('missed','mean'),mean_no_exception=('unnecessary','mean'),hits_p05=('hits',lambda x:np.quantile(x,.05)),hits_p95=('hits',lambda x:np.quantile(x,.95))).reset_index()
    sums['dictionary_missed']=sums.exceptions
    sums['unbiased_random_hits']=sums.reviews*sums.exceptions/sums.files
    for model,loss in [('zero',out.loc[out.exceptions==0]),('positive',out.loc[out.exceptions>0])]:
        assert (loss.hits+loss.missed==loss.exceptions).all() and (loss.hits+loss.unnecessary==loss.reviews).all()
    sums.to_csv(HERE/'mixed_summary.csv',index=False)
    pd.DataFrame(exemplars,columns=['dataset','record','person','low_motion','reviews','rank_random','rank_acc','rank_paired']).to_csv(HERE/'examples.csv',index=False)
    print(sums[sums.budget==.05].pivot(index=['dataset','rate','exceptions','reviews'],columns='method',values='mean_hits').round(2))


if __name__=='__main__':
    simulate()
