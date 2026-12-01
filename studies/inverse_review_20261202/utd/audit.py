"""Independent UTD-MHAD reviewer follow-up, with per-trial predictions."""
from pathlib import Path
from zipfile import ZipFile
import argparse, re, json, hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesClassifier
from joblib import Parallel, delayed

HERE=Path(__file__).resolve().parent
PAIRS={1:'swipe',9:'circle',24:'sit_stand'}
SIGN=np.array([1,1,1,-1,-1,-1.])

def phase(raw):
    grid=np.linspace(0,len(raw)-1,64)
    return np.stack([np.interp(grid,np.arange(len(raw)),c) for c in raw.T],1).reshape(16,4,6).mean(1)

def load(cache):
    records=[]
    with ZipFile(cache/'Inertial.zip') as z:
        for name in sorted(z.namelist()):
            m=re.search(r'a(\d+)_s(\d+)_t(\d+)_inertial\.mat$',name)
            if not m:continue
            a,p,t=map(int,m.groups())
            if a not in (1,2,9,10,24,25):continue
            raw=loadmat(z.open(name))['d_iner']
            assert raw.ndim==2 and raw.shape[1]==6 and np.isfinite(raw).all()
            records.append((a,p,t,raw))
    assert len(records)==192
    return records

def prepare(records,prep):
    out=[]
    for a,p,t,x in records:
        x=x.copy()
        if prep=='end10_debias': x[:,3:]-=x[-10:,3:].mean(0)
        if prep=='gyro_demean': x[:,3:]-=x[:,3:].mean(0)
        if prep=='middle80':
            lo=int(.1*len(x));hi=int(.9*len(x));x=x[lo:hi]
        out.append(phase(x))
    return np.stack(out)

def features(x,rep):
    if rep=='mean6':return x.mean(1)
    if rep=='gyro_mean3':return x[:,:,3:].mean(1)
    if rep=='gyro_phase':return x[:,:,3:].reshape(len(x),-1)
    if rep=='acc_phase':return x[:,:,:3].reshape(len(x),-1)
    return x.reshape(len(x),-1)

def transform(x,how):
    if how=='physical':return x[:,::-1]*SIGN
    if how=='plain':return x[:,::-1]
    return x*SIGN

def fold(a,p,t,x,first,held,prep):
    sel=(a==first)|(a==first+1)
    test=np.flatnonzero(sel&(p==held)); train=np.flatnonzero(sel&(p!=held))
    outs=[];imps=[]
    for ref in (0,1):
        ids=train[a[train]==first+ref]
        for how in ('physical','plain','sign_only'):
            bank=np.concatenate([x[ids],transform(x[ids],how)])
            y=np.repeat([ref,1-ref],len(ids))
            for rep in ('full','mean6','gyro_mean3','gyro_phase','acc_phase'):
                model=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=2,random_state=17,n_jobs=1)
                z=features(bank,rep);model.fit(z,y)
                pred=model.predict(features(x[test],rep))
                fit_acc=(model.predict(z)==y).mean()
                for i,yp in zip(test,pred):
                    outs.append((PAIRS[first],first,held,first+ref,prep,how,rep,int(a[i]),int(t[i]),int(yp+first),float(fit_acc)))
                if rep=='full' and how=='physical':
                    for j,imp in enumerate(model.feature_importances_):
                        imps.append((PAIRS[first],held,first+ref,prep,j//6,j%6,float(imp)))
    return outs,imps

def skeleton(cache,records):
    out=[]
    with ZipFile(cache/'Skeleton.zip') as z:
        names={Path(n).name:n for n in z.namelist()}
        for a,p,t,x in records:
            key=f'a{a}_s{p}_t{t}_skeleton.mat'
            sk=loadmat(z.open(names[key]))['d_skel']
            r=median_filter((sk[11]-sk[8]).T,size=(3,1),mode='nearest')
            r=r-r[0]
            area=.5*np.cross(r,np.roll(r,-1,axis=0)).sum(0)
            length=np.linalg.norm(np.diff(r,axis=0),axis=1).sum()
            chord=np.linalg.norm(r[-1]-r[0])
            out.append((a,p,t,*area,chord,length))
    df=pd.DataFrame(out,columns=['action','person','trial','area_x','area_y','area_z','chord','length'])
    df.to_csv(HERE/'skeleton_signed_area.csv',index=False)
    predictions=[]
    a=df.action.to_numpy();p=df.person.to_numpy();t=df.trial.to_numpy();x=df[['area_x','area_y','area_z']].to_numpy()
    for first in PAIRS:
        for held in range(1,9):
            sel=(a==first)|(a==first+1);test=sel&(p==held)
            for ref in (0,1):
                src=x[(a==first+ref)&(p!=held)]
                scale=np.maximum(src.std(0),1e-6)
                centers=np.stack([src.mean(0),-src.mean(0)])
                d=(((x[test,None]-centers[None])/scale)**2).mean(2)
                pred=np.where(d.argmin(1)==0,first+ref,first+1-ref)
                for aa,pp,tt,yy in zip(a[test],p[test],t[test],pred):
                    predictions.append((PAIRS[first],held,first+ref,aa,tt,yy))
    pd.DataFrame(predictions,columns=['pair','held','source','action','trial','prediction']).to_csv(HERE/'skeleton_area_predictions.csv',index=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('cache',type=Path);ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    records=load(args.cache);a,p,t=[np.array([r[j] for r in records]) for j in range(3)]
    preps=('raw','end10_debias','gyro_demean','middle80')
    allout=[];allimps=[]
    for prep in preps:
        x=prepare(records,prep)
        results=Parallel(n_jobs=args.jobs)(delayed(fold)(a,p,t,x,f,h,prep) for f in PAIRS for h in range(1,9))
        for out,imp in results:allout.extend(out);allimps.extend(imp)
        print(prep,'complete',flush=True)
    df=pd.DataFrame(allout,columns=['pair','first','held','source','preprocessing','transform','features','action','trial','prediction','train_accuracy'])
    df['correct']=df.action==df.prediction
    df['unseen_direction']=df.action!=df.source
    df.to_csv(HERE/'predictions.csv.gz',index=False)
    chosen=df[(df.preprocessing=='raw')&(df['transform']=='physical')&(df.features.isin(['full','mean6','gyro_mean3']))]
    chosen.groupby(['pair','source','features','held']).correct.agg(['sum','count']).to_csv(HERE/'person_results.csv')
    grp=['pair','source','preprocessing','transform','features','unseen_direction']
    sums=df.groupby(grp).agg(n=('correct','size'),correct=('correct','sum'),train_accuracy=('train_accuracy','mean'))
    sums.to_csv(HERE/'summary.csv')
    pd.DataFrame(allimps,columns=['pair','held','source','preprocessing','phase','channel','importance']).to_csv(HERE/'importance.csv.gz',index=False)
    skeleton(args.cache,records)
    manifest={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.cache.glob('*.zip')}
    (HERE/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(sums.loc[(slice(None),slice(None),'raw','physical',slice(None),slice(None)),:].to_string())
if __name__=='__main__':main()
