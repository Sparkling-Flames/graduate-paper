"""Replay CE/KD gradients on fixed development-training minibatches.

This is a CPU float32 diagnostic at archived student checkpoints, not a log of
the original GPU optimization trajectory. Negative gradient cosine is not itself
evidence of harmful supervision. No held-out or external pixels/labels are used.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def flatten(grads):
    return torch.cat([g.detach().reshape(-1) for g in grads]).double()


def main(repo, pixels, output, batches=8, threads=4):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    exp=repo/'experiments/video_kd_pilot'
    sys.path.insert(0,str(exp))
    from train import Model, seed_all
    torch.set_num_threads(threads)
    m=pd.read_csv(exp/'grouped_v2/manifest.csv')
    dev=m.query("dataset=='rlvs_full' and fold>=0").reset_index(drop=True)
    assert len(dev)==924
    pixels=np.load(pixels,mmap_mode='r')
    logits=pd.read_csv(exp/'pretrained_teacher/teacher_logits.csv.gz')
    with np.load(exp/'pretrained_teacher/features.npz') as z:
        ix=pd.Index(z['clips']).get_indexer(dev['clip']);assert (ix>=0).all()
        teacher_features=z['x'][ix]
    rows=[];batch_rows=[];started=time.monotonic()
    seed=20261121
    for fold in range(4):
        tr=dev.fold.ne(fold).to_numpy()
        part=dev[tr].reset_index(drop=True)
        x=torch.tensor(pixels[part['index'].to_numpy()])
        y=torch.tensor(part.label.to_numpy(),dtype=torch.long)
        by_clip=logits.query('fold==@fold').set_index('clip').loc[part['clip']]
        assert by_clip.clip_fold.ge(0).all() and by_clip.clip_fold.ne(fold).all()
        margins=torch.tensor(by_clip[['raw','flip']].to_numpy(),dtype=torch.float32)
        with threadpool_limits(limits=2):
            head=LogisticRegression(C=.1,tol=1e-8,max_iter=5000).fit(
                teacher_features[tr].reshape(-1,512),np.repeat(y.numpy(),2))
        c01=torch.tensor(head.decision_function(teacher_features[tr].reshape(-1,512)).reshape(-1,2),dtype=torch.float32)
        rng=np.random.default_rng(20261206+fold)
        order=rng.permutation(len(part))[:batches*32]
        flips=rng.random(len(part))<.5
        batch_rows.extend(part.iloc[order][['clip','label','group','index']].assign(
            fold=fold,position=np.arange(len(order)),flip=flips[order]).to_dict('records'))
        points=[('initial',0,None)]
        for name,path in [('ce',exp/f'epoch_threshold_review/fits/{fold}/ce_{seed}'),
                          ('kd',exp/f'pretrained_teacher/fits/{fold}/kd_{seed}')]:
            points.extend((name,e,path/f'epoch_{e}.pt') for e in [15,30,60])
        for method,epoch,path in points:
            seed_all(seed)
            model=Model(8).to(memory_format=torch.channels_last_3d)
            if path is not None:model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            model.train()
            params=list(model.parameters())
            for b,start in enumerate(range(0,len(order),32)):
                ids=torch.tensor(order[start:start+32]);flip=torch.tensor(flips[ids.numpy()])
                images=torch.where(flip[:,None,None,None,None],x[ids].flip([3]),x[ids])
                student=model(images).float()
                target_y=y[ids]
                ce=F.cross_entropy(student,target_y)
                gce=flatten(torch.autograd.grad(ce,params,retain_graph=True))
                ce_norm=float(gce.norm())
                scalar_ce=student.detach().softmax(1)[:,1]-target_y
                for target_name,target,temp in [('C1_T2',margins,2.),('C1_T8',margins,8.),('C01_T2',c01,2.)]:
                    margin=target[ids,flip.long()]
                    teacher=torch.stack([-margin/2,margin/2],dim=-1)
                    q=(teacher/temp).softmax(1)
                    kd=F.kl_div((student/temp).log_softmax(1),q,reduction='batchmean')*temp**2
                    gkd=flatten(torch.autograd.grad(kd,params,retain_graph=True))
                    kn=float(gkd.norm());dot=float(torch.dot(gce,gkd))
                    cosine=dot/(ce_norm*kn) if ce_norm*kn>0 else np.nan
                    scalar_kd=temp*((student.detach()/temp).softmax(1)[:,1]-q[:,1])
                    conflict=(scalar_ce*scalar_kd<0)
                    teacher_ok=margin.gt(0).eq(target_y)
                    record=dict(fold=fold,seed=seed,method=method,epoch=epoch,batch=b,n=len(ids),
                        target=target_name,ce=float(ce.detach()),kd=float(kd.detach()),
                        ce_gradient_norm=ce_norm,kd_gradient_norm=kn,gradient_cosine=cosine,
                        logit_gradient_opposition_fraction=float(conflict.float().mean()),
                        teacher_correct_fraction=float(teacher_ok.float().mean()),
                        teacher_correct_opposition_count=int((conflict&teacher_ok).sum()),
                        teacher_wrong_opposition_count=int((conflict&~teacher_ok).sum()))
                    for lam in [.1,.25,.5]:
                        record[f'weighted_norm_ratio_lambda_{lam:g}']=lam*kn/((1-lam)*ce_norm) if ce_norm else np.nan
                        combined=(1-lam)*gce+lam*gkd
                        record[f'combined_vs_ce_cosine_lambda_{lam:g}']=float(torch.dot(combined,gce)/(combined.norm()*gce.norm()))
                    rows.append(record)
            print('gradient probe',fold,method,epoch,'seconds',round(time.monotonic()-started,1),flush=True)
    df=pd.DataFrame(rows);df.to_csv(output/'gradient_minibatches.csv',index=False)
    pd.DataFrame(batch_rows).to_csv(output/'gradient_membership.csv',index=False)
    measures=['ce','kd','ce_gradient_norm','kd_gradient_norm','gradient_cosine',
              'logit_gradient_opposition_fraction','teacher_correct_fraction',
              'weighted_norm_ratio_lambda_0.1','weighted_norm_ratio_lambda_0.25','weighted_norm_ratio_lambda_0.5']
    summary=df.groupby(['method','epoch','target'])[measures].agg(['mean','median','min','max'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(output/'gradient_summary.csv')
    (output/'scope.json').write_text(json.dumps(dict(
        scope='development-training minibatches only; no held-out/external data',
        replay='Archived checkpoints, CPU float32, train-mode BN; not historic training gradients',
        snapshots=[0,15,30,60],student_seed=seed,probe_seed=20261206,
        batches_per_fold=batches,batch_size=32,shared_batch_membership=True,
        teacher_targets=['archived C=1 T=2','archived C=1 T=8','refitted C=.1 T=2'],
        limitation='Gradient opposition can be beneficial regularization. This diagnostic does not establish causal harm.',
        torch=str(torch.__version__),seconds=time.monotonic()-started,
    ),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--pixels',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batches',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();main(a.repo,a.pixels,a.output,a.batches,a.threads)
