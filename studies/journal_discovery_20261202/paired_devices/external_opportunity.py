from pathlib import Path
from zipfile import ZipFile
import re
import sys
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from test_pairs import evaluate,HERE

def prepare(archive):
    meta,wrist,shoe,perm=[],[],[],[]
    with ZipFile(archive) as z:
        names=sorted(n for n in z.namelist() if re.search(r'/S\d-(ADL\d|Drill)\.dat$',n))
        for f,name in enumerate(names):
            who=int(re.search(r'/S(\d)-',name)[1])
            with z.open(name) as stream:
                src=pd.read_csv(stream,sep=r'\s+',header=None,usecols=[0,22,23,24,124,125,126,243]).to_numpy()
            edges=np.flatnonzero((np.diff(src[:,-1])!=0) | (np.abs(np.diff(src[:,0])-1000/30)>1))+1
            for b,chunk in enumerate(np.split(src,edges)):
                if chunk[0,-1]<=0 or not np.isfinite(chunk[0,-1]):continue
                rows,data=[],[]
                for j in range(0,len(chunk)-119,120):
                    a=chunk[j:j+120,1:-1].copy()
                    observed=np.isfinite(a)
                    if not observed[[0,-1]].all() or any(np.diff(np.flatnonzero(col)).max()>4 for col in observed.T):continue
                    for k,col in enumerate(observed.T):
                        if not col.all():a[:,k]=np.interp(np.arange(120),np.flatnonzero(col),a[col,k])
                    rows.append((who,f*100000+b,int(chunk[j,-1]),chunk[j,0]/1000))
                    data.append(resample_poly(a,2,3,axis=0,padtype='line'))
                if len(rows)<6:continue
                shift=np.roll(np.arange(len(rows)),len(rows)//2)
                if np.min(np.abs(np.array(rows)[:,3]-np.array(rows)[shift,3]))<11.999:continue
                perm.extend(len(meta)+shift)
                meta.extend(rows)
                wrist.extend([v[:,:3] for v in data]);shoe.extend([v[:,3:] for v in data])
    m=pd.DataFrame(meta,columns=['person','bout','activity','time'])
    print('retained sources:',(m.bout//100000).nunique(),'of',len(names))
    return m,np.array(wrist),np.array(shoe),np.array(perm)

if __name__=='__main__':evaluate(*prepare(Path(sys.argv[1])),'opportunity_')
