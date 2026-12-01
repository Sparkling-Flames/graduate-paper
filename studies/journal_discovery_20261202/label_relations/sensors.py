"""Compare sensors at exactly the same participant-time rows; label provenance stays explicit."""
from zipfile import ZipFile
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from explore import CACHE,HERE,ACT,PLACE,members

def load():
 frames=[]
 with ZipFile(CACHE/'partition.zip') as z:
  fold={uid:int(re.search(r'fold_(\d+)',n)[1]) for n in z.namelist() if '_test_' in n for uid in z.read(n).decode().split()}
 with ZipFile(CACHE/'features.zip') as f,ZipFile(CACHE/'original_labels.zip') as l:
  fi,li=members(f),members(l)
  for person,uid in enumerate(sorted(fi),1):
   cols=lambda s:s.startswith(('raw_acc:magnitude','watch_acceleration:magnitude')) or s in ['timestamp','label:FIX_walking']
   signals=pd.read_csv(f.open(fi[uid]),compression='gzip',usecols=cols)
   o=pd.read_csv(l.open(li[uid]),compression='gzip',usecols=['timestamp','label_source']+['original_label:'+s for s in ACT+PLACE])
   o.columns=o.columns.str.removeprefix('original_label:')
   d=o.merge(signals,on='timestamp',validate='one_to_one').sort_values('timestamp')
   d['person']=person;d['fold']=fold[uid]
   off=d[PLACE[3:]].eq(1).any(axis=1)
   carry=d[PLACE[:3]].eq(1).any(axis=1)
   d['place']=np.select([off&~carry,carry&~off],['off','carry'],'unknown')
   d['y']=np.select([d.WALKING.eq(1)&d[ACT].eq(1).sum(axis=1).eq(1),d.SITTING.eq(1)&d[ACT].eq(1).sum(axis=1).eq(1)],[1,0],-1)
   d['bout']=((d.y!=d.y.shift())|(d.place!=d.place.shift())|d.timestamp.diff().gt(90)).cumsum()
   d=d[d.y.ge(0)&d.place.ne('unknown')].copy()
   frames.append(d)
 return pd.concat(frames,ignore_index=True)
def main():
 d=load()
 phone=[c for c in d if c.startswith('raw_acc:magnitude')]
 watch=[c.replace('raw_acc:','watch_acceleration:') for c in phone]
 d=d.dropna(subset=['raw_acc:magnitude_stats:std','watch_acceleration:magnitude_stats:std']).copy()
 for name,cols in [('phone',phone),('watch',watch),('fusion',phone+watch)]:
  for fold in sorted(d.fold.unique()):
   train=d.fold!=fold
   model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.08,random_state=917)
   model.fit(d.loc[train,cols],d.loc[train,'y'])
   d.loc[~train,name]=model.predict_proba(d.loc[~train,cols])[:,1]
 d['phone_std']=d['raw_acc:magnitude_stats:std'];d['watch_std']=d['watch_acceleration:magnitude_stats:std']
 scores=[]
 for place,subset in [('carry',d[d.place.eq('carry')]),('off',d[d.place.eq('off')]),('table_only',d[d.place.eq('off')&d.PHONE_AWAY_FROM_ME.ne(1)]),
                      ('away_only',d[d.place.eq('off')&d.PHONE_ON_TABLE.ne(1)])]:
  for source,g in [('all',subset),('clean_agree',subset[subset.y.eq(0)|subset['label:FIX_walking'].eq(1)])]:
   for person,p in g.groupby('person'):
    if p.y.nunique()!=2:continue
    weights=1/p.groupby('bout')['bout'].transform('size')
    for name in ['phone_std','watch_std','phone','watch','fusion']:
     scores.append(dict(place=place,reference=source,person=person,method=name,walk=int(p.y.sum()),sit=int((1-p.y).sum()),bouts=p.bout.nunique(),
                 auc=roc_auc_score(p.y,p[name]),bout_weighted_auc=roc_auc_score(p.y,p[name],sample_weight=weights)))
 scores=pd.DataFrame(scores)
 scores.to_csv(HERE/'sensor_people.csv',index=False)
 print(scores.query("reference=='all'").groupby(['place','method']).agg(people=('person','size'),walk=('walk','sum'),sit=('sit','sum'),auc=('auc','mean'),bout_auc=('bout_weighted_auc','mean')).round(3).to_string())
 p=scores.query("reference=='all'").pivot_table(index=['place','person'],columns='method',values='bout_weighted_auc')
 print('watch-phone per person')
 print((p.watch-p.phone).groupby(level='place').agg(['size','mean','median',lambda a:(a>0).sum()]))
if __name__=='__main__':
 with threadpool_limits(limits=2):main()
