"""Post-hoc simple classifiers: fixed source-only synthesized classes."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from audit import load,prepare,PAIRS,HERE,SIGN,features

def main():
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);args=ap.parse_args()
    records=load(args.cache);a,p,t=[np.array([r[j] for r in records]) for j in range(3)]
    x=prepare(records,'raw');out=[]
    for first in PAIRS:
        for held in range(1,9):
            select=(a==first)|(a==first+1);test=np.flatnonzero(select&(p==held));train=np.flatnonzero(select&(p!=held))
            for ref in (0,1):
                base=train[a[train]==first+ref];real=x[base];synthetic=real[:,::-1]*SIGN
                channel_scale=np.maximum(real.std((0,1)),np.finfo(float).eps)
                for rep in ('full','mean6','gyro_mean3'):
                    bank=features(np.concatenate([real,synthetic])/channel_scale,rep)
                    y=np.repeat([first+ref,first+1-ref],len(real));tx=features(x[test]/channel_scale,rep)
                    centers=np.stack([bank[:len(real)].mean(0),bank[len(real):].mean(0)])
                    for method in ('source_centroid','source_1nn'):
                        if method=='source_centroid':pred=np.array([first+ref,first+1-ref])[((tx[:,None]-centers[None])**2).mean(2).argmin(1)]
                        else:pred=y[((tx[:,None]-bank[None])**2).mean(2).argmin(1)]
                        for i,yp in zip(test,pred):out.append((PAIRS[first],held,first+ref,rep,method,a[i],t[i],yp))
    df=pd.DataFrame(out,columns=['pair','held','source','features','method','action','trial','prediction']);df['correct']=df.action==df.prediction
    df.to_csv(HERE/'simple_rule_predictions.csv',index=False)
    df.groupby(['pair','source','features','method','held']).correct.agg(['sum','count']).to_csv(HERE/'simple_rule_people.csv')
    print(df.groupby(['pair','source','features','method']).correct.agg(['sum','count']).to_string())
if __name__=='__main__':main()
