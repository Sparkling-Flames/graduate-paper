"""Equal real-label budget: add physical inverses to the same mixed opening/closing labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from reversal import extract, HERE

def evaluate(path):
    people, _, objects, labels, data = map(np.array, zip(*extract(path)))
    waves = data[:, :, :12]
    sign = np.array([1,1,1,-1,-1,-1]*2)
    results = []
    for known in [True,False]:
        for obj in sorted(set(objects)):
            for person in sorted(set(people)):
                train=(people!=person)&((objects==obj) if known else (objects!=obj))
                test=(people==person)&(objects==obj)
                if not test.any(): continue
                pairs=np.flatnonzero(train).reshape(-1,2)
                assert np.all(labels[pairs]==[0,1])
                chosen=pairs[np.arange(len(pairs)),np.arange(len(pairs))%2]
                obs, y=waves[chosen],labels[chosen]
                for mode in ['observed','duplicate','plain','physical']:
                    if mode=='observed': x, target=obs,y
                    elif mode=='duplicate': x,target=np.tile(obs,(2,1,1)),np.tile(y,2)
                    else:
                        rev=obs[:,::-1] * (sign if mode=='physical' else 1)
                        x,target=np.concatenate([obs,rev]),np.r_[y,1-y]
                    clf=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17)
                    clf.fit(x.reshape(len(x),-1),target)
                    pred=clf.predict(waves[test].reshape(test.sum(),-1))
                    for direction in [0,1]:
                        use=labels[test]==direction
                        results.append((known,obj,person,mode,direction,int(use.sum()),int(np.sum(pred[use]==direction))))
    df=pd.DataFrame(results,columns=['known_fixture','fixture','person','method','close','n','correct'])
    df.to_csv(HERE/'mixed_controls.csv',index=False)
    print(df.groupby(['known_fixture','method'])[['n','correct']].sum())
if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
