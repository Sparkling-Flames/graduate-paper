"""Apply the locked scalar selector to the additional HHAR clock-reordering sensitivity."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from selector import G,fit_ratio,choose_ratio

HERE=Path(__file__).resolve().parent
CYCLE=HERE.parents[1]
HHAR=CYCLE/'design/hhar_external/local_order'
COLS=[f'{s}-{a}-{i}' for s in ['accel','gyro'] for a in 'xyz' for i in range(60)]


def run():
    with ZipFile(CYCLE.parents[1]/'data/DAGHAR_standardized_v2.zip') as z:
        source=pd.read_csv(z.open('standardized_view/UCI/train.csv'),usecols=COLS)
    ref=fit_ratio(source[COLS].to_numpy(np.float32).reshape(-1,6,60))
    x=np.load(HHAR/'windows.npz')['x']
    meta=pd.read_csv(HHAR/'windows.csv.gz')
    out=[]
    for batch in ('first32','random32'):
        for (user,dev),g in meta[meta[batch]].groupby(['user','device']):
            assert len(g)==32
            for condition,scale in [('native_SI',1.),('artificial_g',1/G)]:
                incoming=x[g.row.to_numpy()].copy()
                incoming[:,:3]*=scale
                chosen=choose_ratio(ref,incoming)
                out.append((batch,user,dev,condition,chosen,chosen==(1 if scale==1 else G)))
    d=pd.DataFrame(out,columns=['batch','user','device','condition','chosen','correct'])
    other=pd.read_csv(HHAR/'decisions.csv').query("method=='gyro_64'")
    comparison=d.merge(other[['batch','user','device','condition','chosen']],on=['batch','user','device','condition'],validate='one_to_one',suffixes=('_ratio','_knn'))
    assert len(comparison)==len(d)==len(other)
    comparison.to_csv(HERE/'ratio_hhar_clock.csv',index=False)
    print(comparison.groupby(['batch','condition']).correct.agg(['sum','count']))
    print('different decisions',(comparison.chosen_ratio!=comparison.chosen_knn).sum())


if __name__=='__main__':
    run()
