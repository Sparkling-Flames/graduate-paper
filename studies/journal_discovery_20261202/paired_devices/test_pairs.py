from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent


def stable_windows(z):
    meta, wrists, ankles, sources = [], [], [], []
    for name in sorted(n for n in z.namelist() if "/Protocol/" in n and n.endswith(".dat")):
        who = int(Path(name).stem[-3:])
        with z.open(name) as stream:
            x = pd.read_csv(stream, sep=r"\s+", header=None, usecols=[0,1,4,5,6,38,39,40]).to_numpy()
        edges = np.flatnonzero((np.diff(x[:,1]) != 0) | (np.abs(np.diff(x[:,0])-.01)>.001))+1
        for bout, block in enumerate(np.split(x, edges)):
            if block[0,1] <= 0:
                continue
            rows, data = [], []
            for t in range(0,len(block)-399,400):
                v=block[t:t+400,2:].copy()
                observed=np.isfinite(v)
                if not observed[[0,-1]].all():
                    continue
                if any(np.diff(np.flatnonzero(col)).max()>11 for col in observed.T):
                    continue
                for j,col in enumerate(observed.T):
                    if not col.all():
                        v[:,j]=np.interp(np.arange(400),np.flatnonzero(col),v[col,j])
                rows.append((who,bout,int(block[0,1]),block[t,0]))
                data.append(v.reshape(80,5,6).mean(axis=1))
            if len(rows)<6:
                continue
            src=np.roll(np.arange(len(rows)), len(rows)//2)
            assert np.min(np.abs(np.array(rows)[:,3] - np.array(rows)[src,3])) >=11.999
            sources.extend(len(meta)+src)
            meta.extend(rows)
            wrists.extend([v[:,:3] for v in data])
            ankles.extend([v[:,3:] for v in data])
    return pd.DataFrame(meta,columns=['person','bout','activity','time']),np.array(wrists),np.array(ankles),np.array(sources)


def features(raw):
    mag=np.linalg.norm(raw,axis=2)
    four=np.concatenate([raw,mag[:,:,None]],axis=2)
    fft=np.abs(np.fft.rfft(four-four.mean(axis=1,keepdims=True),axis=1))**2
    bundles=[four.mean(1),four.std(1),np.abs(np.diff(four,axis=1)).mean(1)]
    bundles+=list(np.quantile(four,[.1,.5,.9],axis=1))
    bundles.extend(np.log1p(fft[:,lo:hi].sum(1)) for lo,hi in [(1,4),(4,10),(10,21),(21,41)])
    return np.column_stack(bundles)


def corr(a,b):
    a=a-a.mean(1,keepdims=True)
    b=b-b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.maximum(1e-12,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))


def joint(w,a):
    w,a=(np.linalg.norm(x,axis=2) for x in [w,a])
    def lags(x,y):
        return np.column_stack([corr(x[:,k:],y[:,:-k]) if k>0 else
                                corr(x[:,:k],y[:,-k:]) if k<0 else corr(x,y)
                                for k in range(-10,11,2)])
    raw=lags(w,a)
    env=lags(uniform_filter1d(np.abs(np.diff(w)),6,axis=1),
             uniform_filter1d(np.abs(np.diff(a)),6,axis=1))
    return np.column_stack([raw,env,np.abs(raw).max(1),np.abs(env).max(1)])


def model():
    return ExtraTreesClassifier(n_estimators=128,class_weight="balanced",random_state=317,n_jobs=4,min_samples_leaf=2)


def evaluate(m,w,a,src,tag):
    wf,af=features(w),features(a)
    good,bad=joint(w,a),joint(w,a[src])
    true=np.column_stack([wf,af,good])
    fake=np.column_stack([wf,af[src],bad])
    arms={'wrist':(wf,wf),'ankle':(af,af),'separate':(true[:,:80],true[:,:80]),
          'fused':(true,true),'swapped':(fake,fake),'frozen_on_swap':(true,fake)}
    rows=[]
    align=[]
    for person,g in m.groupby('person'):
        idx=g.index.to_numpy()
        train=m.person.ne(person).to_numpy()
        for mode,(x,y) in arms.items():
            vote=model().fit(x[train],m.activity[train]).predict(y[idx])
            rows.extend(zip(g.index, [mode]*len(idx), vote))
        clf=model().fit(np.vstack([good[train],bad[train]]),np.repeat([1,0],train.sum()))
        aligned=clf.predict_proba(good[idx])[:,1]
        swapped=clf.predict_proba(bad[idx])[:,1]
        align.extend(zip(idx,aligned,swapped,good[idx,-2],bad[idx,-2]))
    pred=pd.DataFrame(rows,columns=['key','arm','pred']).pivot(index='key',columns='arm',values='pred')
    d=m.join(pred).join(pd.DataFrame(align,columns=['key','true_prob','false_prob','true_ncc','false_ncc']).set_index('key'))
    d.to_csv(HERE/(tag+'predictions.csv.gz'),index=False)
    metrics=[]
    for kind,groups in [('pooled',[('all',d)]),('person',d.groupby('person')),('activity',d.groupby('activity'))]:
        for key,g in groups:
            y=np.repeat([1,0],len(g))
            row=dict(group=kind, key=key,windows=len(g),people=g.person.nunique(),bouts=len(g.drop_duplicates(['person','bout'])),
                     pair_auc=roc_auc_score(y,np.r_[g.true_prob,g.false_prob]),
                     ncc_auc=roc_auc_score(y,np.r_[g.true_ncc,g.false_ncc]),
                     pair_win=np.mean((g.true_prob>g.false_prob)+0.5*(g.true_prob==g.false_prob)))
            for mode in arms:
                row[mode]=f1_score(g.activity,g[mode],labels=np.unique(g.activity),average='macro',zero_division=0) if kind!='activity' else np.mean(g.activity==g[mode])
            metrics.append(row)
    out=pd.DataFrame(metrics)
    out.to_csv(HERE/(tag+'results.csv'),index=False)
    print(out.round(3).to_string(index=False))


if __name__=='__main__':
    import sys
    with ZipFile(Path(sys.argv[1])) as z:
        m,w,a,src=stable_windows(z)
    if len(sys.argv)>2:
        for _,g in m.groupby(['person','bout']):
            idx=g.index.to_numpy()
            src[idx]=np.roll(idx,max(3,len(idx)//3))
        evaluate(m,w,a,src,'third_')
    else:
        evaluate(m,w,a,src,'')
