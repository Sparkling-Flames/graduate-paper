"""One-factor unit stress on frozen UCI heads, evaluated on two independent collections."""
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from score_published import ROOT,ZOO,hubconf


def targets():
    cols = [f'{s}-{k}-{i}' for s in ['accel','gyro'] for k in 'xyz' for i in range(60)]
    with ZipFile(ROOT/'data/DAGHAR_standardized_v2.zip') as archive:
        for domain,n in [('MotionSense',885),('RealWorld_waist',2160)]:
            df = pd.read_csv(archive.open(f'standardized_view/{domain}/test.csv'))
            df = df[df['standard activity code'].isin(range(5))].copy()
            assert len(df)==n and df.groupby('standard activity code').size().nunique()==1
            assert cols==[c for c in df if c in cols]
            x = torch.tensor(df[cols].to_numpy(np.float32)).reshape(-1,6,60)
            g = x.clone(); g[:,:3] /= 9.80665
            assert torch.equal(x[:,3:],g[:,3:])
            meta = df[['user','activity code','standard activity code','window']].rename(columns={'standard activity code':'truth'})
            meta['csv_row_zero_based'] = df.index
            meta['domain'] = domain
            yield meta,x,g


def metrics(g):
    si,small = g.si==g.truth, g.small==g.truth
    return dict(n=len(g),si_correct=int(si.sum()),small_correct=int(small.sum()),
                si_wins=int((si&~small).sum()),small_wins=int((small&~si).sum()),
                changed=int((g.si!=g.small).sum()),si_minus_small_pp=100*(si.mean()-small.mean()))


def run():
    torch.set_num_threads(4)
    arrays = list(targets())
    predictions=[]
    for name in hubconf.list_models(dataset='uci'):
        model=hubconf.get_model(name,head=True)
        state=torch.load(ZOO/(name+'_finetuned.ckpt'),weights_only=True,map_location='cpu')
        model.load_state_dict(state['state_dict'],strict=True)
        model.eval()
        for m,x,g in arrays:
            win=m.copy()
            for cond,inp in [('si',x),('small',g)]:
                with torch.inference_mode():
                    win[cond]=torch.cat([model(v).argmax(1) for v in inp.split(64)]).numpy()
            win['model']=name
            predictions.append(win)
    d=pd.concat(predictions)
    assert d[['domain','csv_row_zero_based','model']].duplicated().sum()==0 and d.model.nunique()==6
    d.to_csv(HERE/'predictions.csv.gz',index=False)
    scores=[]
    for (domain,model),v in d.groupby(['domain','model']):
        for person,g in [('all',v),*v.groupby('user')]:
            for truth,q in [('all',g),*g.groupby('truth')]:
                scores.append(dict(domain=domain,model=model,person=person,truth=truth,**metrics(q)))
    score=pd.DataFrame(scores)
    score.to_csv(HERE/'scores.csv',index=False)
    print(score.query("person=='all' and truth=='all'").to_string(index=False))


if __name__=='__main__':
    run()
