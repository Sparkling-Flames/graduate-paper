"""Sensitivity to activity support and participant-cluster uncertainty, with fixed trained models."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
HERE=Path(__file__).resolve().parent

def audit():
    bounds=[];subsets=[]
    for tag in ['', 'opportunity_', 'third_']:
        d=pd.read_csv(HERE/(tag+'predictions.csv.gz'))
        lab=np.sort(d.activity.unique())
        people=d.person.nunique()
        w=np.random.default_rng(917).multinomial(people,np.repeat(1/people,people),3000)
        scores={}
        methods=['wrist','ankle','separate','fused','swapped','frozen_on_swap']
        for mode in methods:
            cms=np.stack([confusion_matrix(g.activity,g[mode],labels=lab) for _,g in d.groupby('person')])
            cm=np.einsum('bp,pij->bij',w,cms)
            denom=cm.sum(1)+cm.sum(2)
            scores[mode]=np.divide(2*np.diagonal(cm,axis1=1,axis2=2),denom,where=denom>0,out=np.zeros_like(denom,dtype=float)).mean(1)
        for a,b in [('fused','wrist'),('fused','separate'),('swapped','fused'),('frozen_on_swap','fused')]:
            bounds.append([tag,a,b,*np.quantile(scores[a]-scores[b],[.025,.975])])
        strata=({'repeated_test_people':[1,4,5],'stand_sit':[1,4]} if tag.startswith('opportunity') else
                {'walk_run_nordic':[4,5,7],'postures':[1,2,3],'household':[16,17]})
        for group,labels in strata.items():
            g=d[d.activity.isin(labels)]
            score={mode:f1_score(g.activity,g[mode],labels=labels,average='macro',zero_division=0) for mode in methods}
            subsets.append(dict(corpus=tag,subset=group,people=g.person.nunique(),windows=len(g),
               pair_auc=roc_auc_score(np.repeat([1,0],len(g)),np.r_[g.true_prob,g.false_prob]),**score))
    pd.DataFrame(bounds,columns=['corpus','method','baseline','low','high']).to_csv(HERE/'cluster_intervals.csv',index=False)
    out=pd.DataFrame(subsets);out.to_csv(HERE/'activity_subsets.csv',index=False)
    print(out.round(3).to_string(index=False))

if __name__=='__main__':audit()
