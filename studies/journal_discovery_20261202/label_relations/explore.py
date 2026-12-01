from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
CACHE=Path(sys.argv[1])
ACT=['WALKING','SITTING','LYING_DOWN','RUNNING','BICYCLING','STANDING_IN_PLACE','STANDING_AND_MOVING']
PLACE=['PHONE_IN_POCKET','PHONE_IN_HAND','PHONE_IN_BAG','PHONE_ON_TABLE','PHONE_AWAY_FROM_ME']
SENS=['raw_acc:magnitude_stats:std','watch_acceleration:magnitude_stats:std','proc_gyro:magnitude_stats:std','audio_naive:mfcc0:mean']
def members(z):
 return {Path(name).name.split('.')[0]:name for name in z.namelist() if name.endswith('csv.gz')}
def data():
 parts=[]
 with ZipFile(CACHE/'features.zip') as f, ZipFile(CACHE/'original_labels.zip') as l:
  fns,lns=members(f),members(l)
  for person,uid in enumerate(sorted(fns),1):
   cols=['timestamp','label:FIX_walking']+SENS
   fs=pd.read_csv(f.open(fns[uid]),compression='gzip',usecols=cols)
   orig=pd.read_csv(l.open(lns[uid]),compression='gzip',usecols=['timestamp','label_source']+['original_label:'+x for x in ACT+PLACE])
   orig.columns=orig.columns.str.removeprefix('original_label:')
   d=orig.merge(fs,how='inner',on='timestamp',validate='one_to_one')
   d['person']=person
   d['day']=d.timestamp//86400
   d['sixhour']=d.timestamp//21600
   d['threehour']=d.timestamp//10800
   d['hour']=d.timestamp//3600
   d['activity']=np.select([d.WALKING.eq(1),d.SITTING.eq(1)],['walk','sit'],'other')
   d=d[d[ACT].eq(1).sum(axis=1).eq(1)&d.activity.ne('other')].copy()
   carried=d[PLACE[:3]].eq(1).any(axis=1)
   off=d[PLACE[3:]].eq(1).any(axis=1)
   d=d[carried^off].copy()
   d['position']=np.where(d[PLACE[3:]].eq(1).any(axis=1),'off','carry')
   d.rename(columns=dict(zip(SENS,['phone','watch','gyro','audio'])),inplace=True)
   for ch in ['phone','watch','gyro','audio']:
    d[ch+'_ok']=d[ch].notna().astype(int)
   parts.append(d)
 return pd.concat(parts,ignore_index=True)
def match(d,strata):
 rows=[]
 outcomes=['watch_ok','phone_ok','gyro_ok','audio_ok']
 for keys,g in d.groupby(strata):
  n=g.groupby('position').size()
  if 'off' not in n or 'carry' not in n:continue
  means=g.groupby('position')[outcomes].mean()
  diff=means.loc['off']-means.loc['carry']
  rows.append(dict(person=g.person.iloc[0],n_off=n.off,n_carry=n.carry,weight=min(n),**diff.to_dict()))
 if not rows:return dict(strata='+'.join(strata),groups=0)
 a=pd.DataFrame(rows)
 people=[]
 for person,g in a.groupby('person'):
  people.append([person]+np.average(g[outcomes],axis=0,weights=g.weight).tolist())
 person=pd.DataFrame(people,columns=['person']+outcomes)
 return dict(strata='+'.join(strata),groups=len(a),people=len(person),off=int(a.n_off.sum()),carry=int(a.n_carry.sum()),
            matched_per_side=a.weight.sum(),person_mean=np.mean(person.watch_ok),person_median=np.median(person.watch_ok),lower=int((person.watch_ok<0).sum()),higher=int((person.watch_ok>0).sum()),
            **dict(zip(outcomes,np.average(a[outcomes],axis=0,weights=a.weight))))
def main():
 d=data()
 summary=d.groupby(['activity','position']).agg(rows=('person','size'),people=('person','nunique'),watch=('watch_ok','sum'),phone=('phone_ok','sum'),joint=('person',lambda x:0)).reset_index()
 joint=(d.watch_ok*d.phone_ok).groupby([d.activity,d.position]).sum()
 summary['joint']=[joint[a,p] for a,p in zip(summary.activity,summary.position)]
 summary.to_csv(HERE/'support.csv',index=False)
 checks=[]
 for a,g in d.groupby('activity'):
  for name,sub in [('all',g),('phone_available',g[g.phone_ok.eq(1)]),('strict_clean',g[g['label:FIX_walking'].eq(1)] if a=='walk' else g),
                   ('table',g[g.PHONE_AWAY_FROM_ME.ne(1)]),('away',g[g.PHONE_ON_TABLE.ne(1)]),('sensor_users',g[g.person.isin(d[d.watch_ok.eq(1)].person.unique())])]:
   for strata in [['person'],['person','day'],['person','sixhour'],['person','hour'],['person','day','label_source']]:
    checks.append(dict(activity=a,sample=name,**match(sub,strata)))
 pd.DataFrame(checks).to_csv(HERE/'matched.csv',index=False)
 sources=d.groupby(['activity','position','label_source']).agg(rows=('person','size'),people=('person','nunique'),watch=('watch_ok','sum')).reset_index()
 sources.to_csv(HERE/'source.csv',index=False)
 print(summary.to_string(index=False))
 print(pd.DataFrame(checks).query("sample=='all'").round(3).to_string(index=False))
 return d
if __name__=='__main__':main()
