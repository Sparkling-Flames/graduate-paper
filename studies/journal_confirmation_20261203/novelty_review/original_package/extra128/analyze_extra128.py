"""Post-hoc saved-prediction diagnostics only. No training or raw input replay.

Snapshot: Sparkling-Flames/graduate-paper @67b5cb07cbeff96f22bf86f3a0432c2376e25ce5.
Inputs: studies/imu_next/fixed_audio_learners_20261203/{extra128.npz,test_index.csv}.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
d=np.load(HERE/'extra128.npz')
pred=d['predictions']; truth=d['truth']; person=d['person']
idx=pd.read_csv(HERE/'test_index.csv')
assert pred.shape==(2,3,20,2,3,1236)
assert np.array_equal(truth,idx.class_id)
assert np.array_equal(person,idx.person)
K=15

def macro(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    den=cm.sum(-2)+cm.sum(-1)
    return np.divide(200*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(-1)

def cm_for(mask):
    out=np.empty((*pred.shape[:-1],K,K),dtype=int)
    y=truth[mask]
    for t in np.ndindex(pred.shape[:-1]):
        out[t]=np.bincount(K*y+pred[t][mask],minlength=K*K).reshape(K,K)
    return out

def differences(cells):
    g=cells[1]-cells[0]
    e=g[:,0]-g[:,1:].mean(axis=1)
    return {'gains_source_offset_pp':g.tolist(),'same_exposure_effect_pp':float(e[0]),
            'other_position_effect_pp':float(e[1]),'difference_of_effects_pp':float(e[0]-e[1]),
            'same_unseen_gain_pp':float(g[0,1:].mean())}

result={'status':'post-hoc, frozen fitted predictions only; no refitting',
        'input_snapshot':'67b5cb07cbeff96f22bf86f3a0432c2376e25ce5','groups':{}}
cms={}
for name,mask in [('all',np.ones(len(truth),bool)),('android',idx.platform.eq('android').to_numpy()),('iphone',idx.platform.eq('iphone').to_numpy())]:
    cm=cm_for(mask);cms[name]=cm
    accuracy=100*(pred[...,mask]==truth[mask]).mean(-1).mean(axis=(1,2))
    f1=macro(cm).mean(axis=(1,2))
    correct=(pred[...,mask]==truth[mask])
    changed=(pred[0][...,mask]!=pred[1][...,mask]).mean(-1).mean(axis=(0,1))
    corrected=(~correct[0]&correct[1]).mean(-1).mean(axis=(0,1))
    introduced=(correct[0]&~correct[1]).mean(-1).mean(axis=(0,1))
    people=np.unique(person[mask]);n=np.array([(person[mask]==p).sum() for p in people])
    # Each score is first averaged over rotations/seeds; accuracy is linear in correct counts.
    counts=np.stack([correct[...,person[mask]==p].sum(-1).mean(axis=(1,2)) for p in people],axis=-1)
    w=np.random.default_rng(2718).multinomial(len(people),np.full(len(people),1/len(people)),size=2000)
    boot=100*np.einsum('usjp,bp->usjb',counts,w)/(w@n)
    g=boot[1]-boot[0];effect=g[:,0]-g[:,1:].mean(axis=1)
    intervals={key:np.percentile(vals,[2.5,97.5]).tolist() for key,vals in {
        'same_exposure_effect_pp':effect[0],'other_position_effect_pp':effect[1],
        'difference_of_effects_pp':effect[0]-effect[1],
        'same_seen_gain_pp':g[0,0],'same_unseen_gain_pp':g[0,1:].mean(axis=0)}.items()}
    result['groups'][name]={'n_windows':int(mask.sum()),'n_people':int(len(people)),
        'accuracy':differences(accuracy),'macro_f1':differences(f1),
        'accuracy_95pct_participant_bootstrap':intervals,
        'prediction_change_fraction_source_offset':changed.tolist(),
        'errors_corrected_fraction_source_offset':corrected.tolist(),
        'errors_introduced_fraction_source_offset':introduced.tolist()}

def mixture_gains(alpha):
    # alpha is target iPhone WINDOW mass. Keep each platform's within-platform joint labels/predictions fixed.
    cm=(1-alpha)*cms['android']/416+alpha*cms['iphone']/820
    scores=macro(cm).mean(axis=(1,2))
    g=scores[1]-scores[0]
    return float(g[0,0]),float(g[0,1:].mean())

grid=np.linspace(0,1,1001)
vals=[mixture_gains(a) for a in grid]
roots=[]
for l,r,vl,vr in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
    if vl[1]*vr[1]<0:roots.append(float(brentq(lambda a:mixture_gains(a)[1],l,r)))
ga=result['groups']['android']['accuracy']['same_unseen_gain_pp']
gi=result['groups']['iphone']['accuracy']['same_unseen_gain_pp']
fga=result['groups']['android']['macro_f1']['same_unseen_gain_pp']
fgi=result['groups']['iphone']['macro_f1']['same_unseen_gain_pp']
result['platform_mixture']={'definition':'alpha=iPhone window mass; each platform conditional confusion tables frozen; average score over 3 rotations and 20 seeds after recomputing mixture macro-F1; unseen average of two offsets',
    'observed_iphone_fraction':820/1236,'pooled_macro_f1_unseen_roots':roots,
    'accuracy_unseen_root':float(-ga/(gi-ga)),
    'mean_of_platform_macro_f1_unseen_root':float(-fga/(fgi-fga)),
    'sample_alpha_and_gains':{str(a):mixture_gains(a) for a in [0,.25,.5,820/1236,.75,1]},
    'limits':'descriptive reweighting sensitivity, no refit, no deployment guarantee or uncertainty interval for root'}

(HERE/'extra128_metric_and_mixture_diagnostic.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
