"""Apply the same reversal hypothesis on the official HAPT participant split."""
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from reversal import phase_bins, data, HERE


def run(path):
    events=[]
    with ZipFile(path) as z:
        lab=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        test_ids=np.unique(np.loadtxt(z.open('Test/subject_id_test.txt'),dtype=int))
        train_ids=np.unique(np.loadtxt(z.open('Train/subject_id_train.txt'),dtype=int))
        assert not set(train_ids)&set(test_ids)
        for rec,person in np.unique(lab[:,:2],axis=0):
            labs=lab[(lab[:,0]==rec)&(lab[:,1]==person)]
            xy=np.column_stack([np.loadtxt(z.open(f'RawData/{channel}_exp{rec:02}_user{person:02}.txt')) for channel in ['acc','gyro']])
            for low in [7,9,11]:
                first=labs[labs[:,2]==low]
                second=labs[labs[:,2]==low+1]
                for a,b in zip(first,second):
                    signals=[]
                    for row in [a,b]:
                        seq=xy[row[-2]-1:row[-1]]
                        signals.append(phase_bins(seq,np.arange(len(seq))/50))
                    if all(s is not None for s in signals):
                        events.extend((person,rec,low,y,x) for y,x in enumerate(signals))
    p,r,pair,y,x=map(np.array,zip(*events))
    result=[]
    for low in [7,9,11]:
        tr=(pair==low)&np.isin(p,train_ids)
        te=(pair==low)&np.isin(p,test_ids)
        for method in ('real','real_half','open_physical','open_plain','open_sign_only','close_physical','close_plain','close_sign_only'):
            if method=='real': train,labels=x[tr],y[tr]
            elif method=='real_half':
                idx=np.flatnonzero(tr).reshape(-1,2)
                keep=idx[np.arange(len(idx)),np.arange(len(idx))%2]
                train,labels=x[keep],y[keep]
            else:
                ref=int(method.startswith('close'))
                base=x[tr&(y==ref)]
                if 'sign_only' in method: synth=base*np.array([1,1,1,-1,-1,-1])
                else: synth=base[:,::-1,:]*(np.array([1,1,1,-1,-1,-1]) if 'physical' in method else 1)
                train,labels=np.concatenate([base,synth]),np.repeat([ref,1-ref],len(base))
            for mode in ['all','change']:
                model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
                pred=model.fit(data(train,mode),labels).predict(data(x[te],mode))
                for person in np.unique(p[te]):
                    for target in [0,1]:
                        ix=(p[te]==person)&(y[te]==target)
                        result.append((low,method,mode,person,target,ix.sum(),sum(pred[ix]==target)))
    rows=pd.DataFrame(result,columns=['first_activity_code','training','features','person','opposite','n','correct'])
    rows.to_csv(HERE/'hapt_outcomes.csv',index=False)
    print('LABELS, PAIRS',sum(lab[:,2]>6),len(p)//2,'train and test people',len(train_ids),len(test_ids),'test records',len(np.unique(r[np.isin(p,test_ids)])))
    print(rows.groupby(['features','training'])[['correct','n']].sum())


if __name__=='__main__':run(Path(sys.argv[1]))
