"""Recompute the fixed-budget two-real-opposite prototype comparator."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from audit import load,prepare,PAIRS,HERE

def order(candidates,people,seed):
    rng=np.random.default_rng(seed)
    groups=[list(rng.permutation(candidates[people[candidates]==p])) for p in rng.permutation(np.unique(people[candidates]))]
    return [g[k] for k in range(max(map(len,groups))) for g in groups if k<len(g)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);args=ap.parse_args()
    records=load(args.cache);a,p,t=[np.array([r[j] for r in records]) for j in range(3)]
    x=prepare(records,'raw');out=[]
    for first in PAIRS:
        for held in range(1,9):
            select=(a==first)|(a==first+1);test=np.flatnonzero(select&(p==held));train=np.flatnonzero(select&(p!=held))
            for ref in (0,1):
                base=train[a[train]==first+ref]
                lookup={(p[i],t[i]):i for i in train[a[train]!=first+ref]}
                for seed in (17,29,43):
                    chosen=order(base,p,seed)[:2]
                    remaining=np.array([i for i in base if i not in chosen])
                    opposite=np.array([lookup[p[i],t[i]] for i in chosen])
                    bank=np.r_[remaining,opposite];y=a[bank]-first
                    scale=np.maximum(x[remaining].std(axis=(0,1)),np.finfo(float).eps)
                    centers=np.stack([x[bank[y==v]].mean(0) for v in (0,1)])
                    d=(((x[test,None]-centers[None])/scale)**2).mean((2,3));pred=d.argmin(1)+first
                    for i,yp in zip(test,pred):out.append((PAIRS[first],held,first+ref,seed,a[i],t[i],yp))
    df=pd.DataFrame(out,columns=['pair','held','source','seed','action','trial','prediction']);df['correct']=df.action==df.prediction
    df.to_csv(HERE/'two_real_template_predictions.csv',index=False)
    print(df.groupby(['pair','source','seed']).correct.agg(['sum','count']).to_string())
if __name__=='__main__':main()
