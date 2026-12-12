"""Paired one-source SwAV pilot. Run after run.py with its frozen source selections."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys
from time import perf_counter
from types import ModuleType
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from run import DATA, HERE, COLS, hapt

sys.path[:0] = [str(DATA/'swav_source_09cb252'), str(DATA/'published_encoders/packages')]
from src.backbones.resnet_se5 import ResNetSE5
from src.models.swav_har import SwAVModel


def published_loss():
    with ZipFile(DATA/'SwAV_HAR_public.zip') as z:
        name = next(n for n in z.namelist() if n.endswith('/training/swav_loss.py'))
        mod = ModuleType('published_swav_loss')
        exec(compile(z.read(name),name,'exec'),mod.__dict__)
    return mod.swav_loss


def source_signals():
    with ZipFile(DATA/'DAGHAR_standardized_v2.zip') as z:
        raw = pd.read_csv(z.open('standardized_view/UCI/train.csv'))
    raw = raw.rename(columns={'serial':'rec','activity code':'activity','standard activity code':'label'})
    support = pd.read_csv(HERE/'source_selections.csv.gz').query('seed==271')
    core = raw[raw.user<=21].sort_values(['user','label','rec','window'])
    key = ['user','rec','activity','window','label']
    output = {}
    for roster in ('28-29-30','22-23-25','23-25-26'):
        added = support[support.people==roster][key].merge(raw,on=key,validate='one_to_one').sort_values(['user','label','rec','window'])
        ordered = pd.concat((core,added))
        assert len(ordered)==1873 and len(added)==306
        output[roster] = torch.tensor(ordered[COLS].to_numpy().reshape(-1,6,60),device='cuda',dtype=torch.float32)
    return output


def augment(x):
    b,c,t = x.shape
    shift = torch.randint(-3,4,(b,1,1),device=x.device)
    indices = (torch.arange(t,device=x.device).reshape(1,1,-1)+shift).clamp(0,t-1)
    moved = x.gather(2,indices.expand(b,c,t))
    scale = 0.9+0.2*torch.rand(b,c,1,device=x.device)
    return moved*scale+0.02*x.std(dim=2,keepdim=True)*torch.randn_like(x)


def probe(model, hsignals, meta, seed, roster):
    model.eval()
    with torch.no_grad():
        embeddings = torch.cat([model.forward_backbone(x) for x in hsignals.split(128)]).cpu().numpy()
    tr = meta.user<=21
    lin = make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=271))
    lin.fit(embeddings[tr],meta.loc[tr,'label'])
    win = meta.loc[~tr].copy()
    win['prediction'] = lin.predict(embeddings[~tr]); win['seed'] = seed; win['people'] = roster
    assert len(win)==570 and len(win[win.label==6])==37
    return win


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    meta,hx,_ = hapt(return_signal=True)
    hsignals = torch.tensor(hx,device='cuda',dtype=torch.float32)
    sources,loss_fn = source_signals(),published_loss()
    metrics, predictions, learning = [],[],[]
    for seed in (271,272):
        initial = None
        for roster,signal in sources.items():
            torch.manual_seed(seed)
            model = SwAVModel(ResNetSE5(),output_dim=128,hidden_mlp=256,nmb_prototypes=60).cuda()
            tensor = torch.cat([p.flatten() for p in model.parameters()]).detach()
            if initial is None:
                initial=tensor.clone()
                predictions.append(probe(model,hsignals,meta,seed,'untrained'))
            else:
                assert torch.equal(initial,tensor)
            model.train()
            opt = torch.optim.AdamW(model.parameters(),lr=.001)
            # Augmentations and batch permutations start at identical RNG states in each arm.
            torch.manual_seed(seed+1000)
            start = perf_counter()
            for epoch in range(1,13):
                losses = []
                batches = torch.randperm(len(signal),device='cuda').split(128)
                for step,batch in enumerate(batches):
                    model.normalize_prototypes()
                    x=signal[batch]
                    z,out=model([augment(x),augment(x)])
                    loss,_=loss_fn(out,z.detach(),model.prototypes.weight,[0,1],2,len(x),.1,.05,3)
                    opt.zero_grad(set_to_none=True)
                    loss.backward(); opt.step()
                    losses.append(float(loss.detach().cpu()))
                    if epoch==1 and step==4:
                        print('5-step seconds',seed,roster,round(perf_counter()-start,2),flush=True)
                learning.append((seed,roster,epoch,float(np.average(losses,weights=[len(b) for b in batches])),perf_counter()-start))
            assert np.isfinite(np.array(losses)).all()
            predictions.append(probe(model,hsignals,meta,seed,roster))
            print('finished',seed,roster,round(perf_counter()-start,1),flush=True)
            wins=pd.concat(predictions)
            wins.to_csv(HERE/'neural_predictions.csv.gz',index=False)
            pd.DataFrame(learning,columns=['seed','people','epoch','loss','seconds_elapsed']).to_csv(HERE/'neural_learning.csv',index=False)
    for (seed,roster),win in wins.groupby(['seed','people']):
        for person,g in [('all',win),*win.groupby('user')]:
            right=g.label==g.prediction; pos=g.label==6
            metrics.append((seed,roster,person,len(g),right.sum(),pos.sum(),(right&pos).sum(),((g.prediction==6)&~pos).sum()))
    out=pd.DataFrame(metrics,columns=['seed','people','test_person','n','correct','transitions','transition_correct','transition_fp'])
    out.to_csv(HERE/'neural_scores.csv',index=False)
    print(out.query("test_person=='all'").to_string(index=False))


if __name__=='__main__':
    main()
