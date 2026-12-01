from sensors import load,HERE
import numpy as np
import pandas as pd
def main():
 d=load().dropna(subset=['raw_acc:magnitude_stats:std','watch_acceleration:magnitude_stats:std'])
 cnt=d.groupby(['person','place','y']).bout.nunique().unstack().rename(columns={0:'sit_bouts',1:'walk_bouts'})
 s=pd.read_csv(HERE/'sensor_people.csv').query("place in ['off','carry']")
 p=s.pivot_table(index=['person','place','reference'],columns='method',values='bout_weighted_auc').join(cnt)
 rows=[]
 for ref,g in p.groupby(level='reference'):
  g=g.droplevel('reference')
  for min_bouts in [1,3,5]:
   sub=g[(g.walk_bouts>=min_bouts)&(g.sit_bouts>=min_bouts)]
   wide=(sub.watch-sub.phone).unstack().dropna()
   if not len(wide):continue
   delta=(wide.off-wide.carry).values
   boot=np.random.default_rng(719).choice(delta,(5000,len(delta))).mean(axis=1)
   low,high=np.percentile(boot,[2.5,97.5])
   rows.append(dict(reference=ref,min_bouts=min_bouts,people=len(wide),watch_advantage_carried=wide.carry.mean(),watch_advantage_off=wide.off.mean(),interaction=delta.mean(),
                    positive_people=(delta>0).sum(),lower=low,upper=high,min_leave_one_out=(delta.sum()-delta.max())/(len(delta)-1) if len(delta)>1 else np.nan))
 t=pd.DataFrame(rows); t.to_csv(HERE/'same_people.csv',index=False); print(t.round(3).to_string(index=False))
 print(cnt.groupby(level='place').sum())
if __name__=='__main__':main()
