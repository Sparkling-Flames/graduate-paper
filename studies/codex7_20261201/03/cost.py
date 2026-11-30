"""Stress the case mix while keeping audit ordering fixed. Costs are ratios, not measured time."""
import numpy as np
import pandas as pd
from review import HERE,BUDGETS,RATES,METHODS,REPS,count,inputs,load


def run():
    info,arr=inputs(load(),'HAR-PMD'); n=len(info)
    quiet=info.low_motion.to_numpy()
    assert quiet.sum()==186
    data=[]
    for rep in range(REPS):
        rng=np.random.default_rng([271,0,rep]); mixed=rng.permutation(n); ticket=rng.permutation(n)
        low=mixed[quiet[mixed]]; active=mixed[~quiet[mixed]]
        for kind,order in [('low_first',np.r_[low,active]),('other_first',np.r_[active,low])]:
            for rate in RATES[1:]:
                f=count(rate,n); mask=np.zeros(n,bool); mask[order[:f]]=True
                ranks={'random':np.argsort(ticket)}
                for m in METHODS:
                    s=np.where(mask,arr[m,True],arr[m,False]); ranks[m]=np.lexsort((ticket,-s))
                for budget in BUDGETS:
                    k=count(budget,n)
                    for m,r in ranks.items():
                        i=r[:k]; h=mask[i].sum()
                        data.append((kind,rate,f,budget,k,rep,m,h,(mask&quiet).sum(),(mask[i]&quiet[i]).sum()))
    t=pd.DataFrame(data,columns=['placement','rate','exceptions','budget','reviews','rep','method','hits','low_exceptions','low_found'])
    groups=['placement','rate','exceptions','budget','reviews','method']
    a=t.groupby(groups).agg(mean_hits=('hits','mean'),low_exceptions=('low_exceptions','mean'),mean_low_found=('low_found','mean'),p05=('hits',lambda v:np.quantile(v,.05)),p95=('hits',lambda v:np.quantile(v,.95))).reset_index()
    a.to_csv(HERE/'composition.csv',index=False)
    base=pd.read_csv(HERE/'mixed_summary.csv').assign(placement='uniform')
    mix=a.assign(dataset='HAR-PMD',native='SI',files=n)
    keys=['dataset','native','files','placement','rate','exceptions','budget','reviews','method','mean_hits']
    s=pd.concat([base[keys],mix[keys]],ignore_index=True)
    # Relative to dictionary-only: same one-time dictionary lookup in all methods.
    # Expected loss = untouched exceptions * error cost + opened files * review cost.
    s['max_review_cost_per_error']=s.mean_hits/s.reviews
    s['minimum_error_cost_per_review']=np.divide(s.reviews,s.mean_hits,out=np.full(len(s),np.inf),where=s.mean_hits>0)
    for price in (.1,.5,1):
        s[f'net_errors_avoided_at_cost_{price}']=s.mean_hits-price*s.reviews
    s.to_csv(HERE/'cost_break_even.csv',index=False)
    print(a[(a.budget==.05)].pivot(index=['placement','rate','exceptions','reviews'],columns='method',values='mean_hits').round(2))


if __name__=='__main__':
    run()
