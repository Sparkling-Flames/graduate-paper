"""Fit within-person classifiers; persist inner choices before opening outer scores."""
import argparse
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
MODES = ('published','rms')
CLASSES = np.array([1,2,4,5])


def scores(truth, predictions):
    y = np.searchsorted(CLASSES,truth)
    result = []
    for pred in predictions:
        matrix = np.bincount(4*y+np.searchsorted(CLASSES,pred),minlength=16).reshape(4,4)
        den = matrix.sum(1)+matrix.sum(0)
        result.append(np.divide(200*matrix.diagonal(),den,out=np.zeros(4),where=den>0).mean())
    return np.array(result)


def choose(pub, rms):
    if abs(pub-rms)<=1e-10:
        return 'tie'
    return 'published' if pub>rms else 'rms'


def fits(person, x, labels, train, test):
    assert len(np.intersect1d(train,test)) == 0
    result = np.empty((2,20,len(test)),dtype='uint8')
    companion = x[:,6:18] if person==4 else x[:,6:]
    for m in range(2):
        values=np.column_stack([x[:,3*m:3*m+3],companion]).astype('float32')
        train_x, test_x = values[train], values[test]
        for seed in range(1,21):
            model = ExtraTreesClassifier(n_estimators=8,criterion='entropy',class_weight='balanced',
                                         max_features='sqrt',random_state=seed,n_jobs=1)
            model.fit(train_x,labels[train])
            result[m,seed-1]=model.predict(test_x)
    return result


def inner_task(fold, current, person, group, x, labels):
    target=group.target.to_numpy()
    preds=[]
    for col in ['same_anchor','other_anchor']:
        preds.append(fits(person,x,labels,group[col].to_numpy(),target))
    return fold, group.index.to_numpy(), np.array(preds)


def run_inner(x, index, labels):
    a=pd.read_csv(HERE/'assignment.csv.gz')
    pred=np.empty((2,2,20,len(a)),dtype='uint8')
    jobs=(delayed(inner_task)(f,c,p,g,x,labels) for (f,c,p),g in a.groupby(['outer','current','person']))
    for fold, rows, out in Parallel(n_jobs=4,prefer='threads')(jobs):
        pred[:,:,:,rows]=out
    np.savez_compressed(HERE/'inner_predictions.npz',pred=pred)
    choices=[]
    budget=[]
    for (fold,current,person),g in a.groupby(['outer','current','person']):
        assert (index.loc[g.same_anchor,'label'].to_numpy()==index.loc[g.other_anchor,'label'].to_numpy()).all()
        budget.append((fold,current,person,len(g),len(g),len(g)))
    pd.DataFrame(budget,columns=['outer','target_run','person','same_train','other_train','targets']).to_csv(HERE/'inner_budget.csv',index=False)
    for fold,g in a.groupby('outer'):
        for s,name in enumerate(['same','other']):
            pub,rms = [scores(g.label,pred[s,m][:,g.index]).mean() for m in range(2)]
            choices.append((fold,name,pub,rms,choose(pub,rms)))
    table=pd.DataFrame(choices,columns=['fold','validation','published','rms','first'])
    table.to_csv(HERE/'inner_choices.csv',index=False)
    print(table.to_string(index=False),flush=True)


def outer_task(fold,person,index,x,labels):
    rows=index.person==person
    train=index.index[rows & (index.run!=fold)].to_numpy()
    test=index.index[rows & (index.run==fold)].to_numpy()
    return fold,person,train.size,test,fits(person,x,labels,train,test)


def run_outer(x,index,labels):
    choices=pd.read_csv(HERE/'inner_choices.csv').pivot(index='fold',columns='validation',values='first')
    pred=np.empty((4,20,len(index)),dtype='uint8')
    budget=[]
    for f,p,n,rows,out in Parallel(n_jobs=4,prefer='threads')(delayed(outer_task)(f,p,index,x,labels)
                    for f in range(1,6) for p in range(1,5)):
        pred[:2,:,rows]=out
        for k,name in enumerate(['same','other']):
            pred[k+2][:,rows]=out[int(choices.at[f,name]=='rms')]
        budget.append((f,p,n,len(rows)))
    pd.DataFrame(budget,columns=['fold','person','training','targets']).to_csv(HERE/'outer_budget.csv',index=False)
    np.savez_compressed(HERE/'outer_predictions.npz',pred=pred)
    groups=[('all',index.index),('p1_to_3',index.index[index.person!=4])]
    groups += [(f'fold_{k}',g.index) for k,g in index.groupby('run')]
    groups += [(f'person_{k}',g.index) for k,g in index.groupby('person')]
    groups += [(f'person_{p}_fold_{f}',g.index) for (p,f),g in index.groupby(['person','run'])]
    summary=[]
    for name,rows in groups:
        pub,rms,same,other=[scores(labels[rows],block[:,rows]).mean() for block in pred]
        summary.append((name,len(rows),pub,rms,choose(pub,rms),same,other,other-same,other-pub))
    table=pd.DataFrame(summary,columns=['group','targets','published','rms','outer_first','select_same',
                                        'select_other','other_minus_same','other_minus_published'])
    table.to_csv(HERE/'outer_scores.csv',index=False)
    print(table.head(11).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['inner','outer'])
    phase=parser.parse_args().phase
    print('Python',platform.python_version(),'sklearn',sklearn.__version__,phase,flush=True)
    idx=pd.read_csv(HERE/'window_index.csv')
    x=np.load(HERE/'window_features.npz')['features']
    (run_inner if phase=='inner' else run_outer)(x,idx,idx.label.to_numpy())
