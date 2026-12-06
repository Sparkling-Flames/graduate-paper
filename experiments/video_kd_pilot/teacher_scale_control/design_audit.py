"""Independent recomputation of the local scale-control premise; no student training."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    pilot = args.repo/'experiments/video_kd_pilot'
    cloud = pilot/'cloud_followup_20261206'
    dev = pd.read_csv(pilot/'grouped_v2/manifest.csv').query("dataset=='rlvs_full' and fold>=0")
    assert len(dev)==924 and dev['clip'].is_unique and dev.group.nunique()==80
    original = pd.read_csv(pilot/'pretrained_teacher/teacher_logits.csv.gz')
    regularized = pd.read_csv(cloud/'head_targets/teacher_C0p1_training_logits.csv.gz')
    target_rows, scales = [], {}
    for fold in range(4):
        train = dev[dev.fold.ne(fold)]
        old = original[original.fold.eq(fold)].set_index('clip', verify_integrity=True).loc[train['clip']]
        new = regularized[regularized.fold.eq(fold)].set_index('clip', verify_integrity=True).loc[train['clip']]
        for frame in [old,new]:
            np.testing.assert_array_equal(frame.clip_fold,train.fold)
            np.testing.assert_array_equal(frame.label,train.label)
        z1=old[['raw','flip']].to_numpy(); z01=new[['raw','flip']].to_numpy()
        scale=np.abs(z01).mean()/np.abs(z1).mean(); scales[fold]=float(scale)
        scaled=scale*z1
        assert scale>0 and np.array_equal(scaled>0,z1>0)
        assert abs(np.abs(scaled).mean()-np.abs(z01).mean())<1e-12
        row=dict(fold=fold,train_clips=len(train),train_views=z1.size,scale=scale,
                 c1_mean_abs=np.abs(z1).mean(),scaled_mean_abs=np.abs(scaled).mean(),
                 c01_mean_abs=np.abs(z01).mean(),residual_mean_abs=np.abs(z01-scaled).mean(),
                 residual_rms=np.sqrt(np.mean((z01-scaled)**2)),
                 changed_teacher_views=int(np.sum((z01>0)!=(scaled>0))))
        for name,z in [('C1',z1),('scaled_C1',scaled),('C01',z01)]:
            q=expit(z/2)
            row[name+'_mean_entropy']=np.mean(np.logaddexp(0,z/2)-q*z/2)
            row[name+'_mean_maxprob']=np.maximum(q,1-q).mean()
        target_rows.append(row)
    data=pd.read_csv(cloud/'fit_analysis/all/analysis_predictions.csv.gz')
    data=data[data.rule.eq('fixed30')]
    keys=['fold','seed','clip']
    base=data[data.method.eq('C1_lambda0.5')].set_index(keys)
    reg=data[data.method.eq('C01_lambda05')].set_index(keys).loc[base.index]
    ce=data[data.method.eq('CE')].set_index(keys).loc[base.index]
    assert len(base)==924 and base.index.is_unique
    np.testing.assert_array_equal(base.label,reg.label)
    np.testing.assert_array_equal(base.label,ce.label)
    old_good=(base.p>.5)==base.label; new_good=(reg.p>.5)==reg.label
    transitions=[]
    for label in [0,1]:
        mask=base.label.eq(label)
        transitions.append(dict(label=label,corrected=int((mask&~old_good&new_good).sum()),
                                introduced=int((mask&old_good&~new_good).sum())))
    posthoc=[]
    for fold,g in base.reset_index().groupby('fold'):
        margin=g.logit1-g.logit0; scaled=margin*scales[fold]; y=g.label
        assert np.array_equal(margin>0,scaled>0)
        auc=roc_auc_score(y,margin); assert auc==roc_auc_score(y,scaled)
        posthoc.append(dict(fold=fold,auc=auc,decisions_changed=0,
                            nll_before=np.logaddexp(0,-(2*y-1)*margin).mean(),
                            nll_after=np.logaddexp(0,-(2*y-1)*scaled).mean(),
                            high_errors_before=int(((margin.gt(0)!=y)&(expit(np.abs(margin))>=.95)).sum()),
                            high_errors_after=int(((scaled.gt(0)!=y)&(expit(np.abs(scaled))>=.95)).sum())))
    confidence=np.maximum(ce.p,1-ce.p)
    opportunities=(ce.p.gt(.5)!=ce.label)&(ce.teacher_margin.gt(0)==ce.label)
    bins=[]
    for lo,hi in [(.5,.75),(.75,.95),(.95,np.inf)]:
        mask=opportunities&(confidence>=lo)&(confidence<hi)
        bins.append(dict(confidence_low=lo,confidence_high=hi,opportunities=int(mask.sum()),
                         recovered=int((mask&old_good).sum())))
    pooled=base.reset_index()
    pooled_margin=pooled.logit1-pooled.logit0
    pooled_scaled=pooled_margin*pooled.fold.map(scales)
    ce_good=ce.p.gt(.5)==ce.label
    args.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(target_rows).to_csv(args.output/'target_scope_and_residual.csv',index=False)
    pd.DataFrame(posthoc).to_csv(args.output/'posthoc_recomputed.csv',index=False)
    pd.DataFrame(transitions).to_csv(args.output/'C01_vs_C1_class_changes.csv',index=False)
    pd.DataFrame(bins).to_csv(args.output/'CE_error_opportunities_recomputed.csv',index=False)
    summary=dict(scope='924 development clips; only outer-training clips enter scale estimation',
                 source_base_commit='3e3cbc2e23467f482a7cc2d5549e877fb869d695',
                 training_views=sum(r['train_views'] for r in target_rows),
                 training_scales=scales,student_retraining=False,
                 corrected=int((~old_good&new_good).sum()),introduced=int((old_good&~new_good).sum()),
                 changed_decisions=int((old_good!=new_good).sum()),
                 posthoc_mean_nll_before=float(np.mean([r['nll_before'] for r in posthoc])),
                 posthoc_mean_nll_after=float(np.mean([r['nll_after'] for r in posthoc])),
                 posthoc_decisions_changed=0,
                 within_fold_auc_identical=True,
                 diagnostic_only_pooled_auc_before=float(roc_auc_score(pooled.label,pooled_margin)),
                 diagnostic_only_pooled_auc_after=float(roc_auc_score(pooled.label,pooled_scaled)),
                 mean_within_fold_auc=float(np.mean([r['auc'] for r in posthoc])),
                 C1_vs_CE_corrected=int((~ce_good&old_good).sum()),
                 C1_vs_CE_introduced=int((ce_good&~old_good).sum()),
                 inference_limit='Mean absolute margin matching does not isolate target ranking changes or imply gradient matching.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
