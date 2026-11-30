"""Compare the already fixed methods at higher automatic file coverage."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from run import load_dataset, DATASETS, generate_encodings, observe, predict, rounded, measure

HERE = Path(__file__).resolve().parent
DEST = HERE / "followup/high_coverage"
METHODS = ["record_A","bundle_median","bundle_topgyro3","low_motion_borrow","guarded_low_borrow","low_motion_defer"]
POINTS = {"primary_13_of_17":(13,17),"coverage_90":(90,100),"coverage_95":(95,100),"coverage_100":(100,100)}
SCENARIOS = ["shared","exception_10pct"]


def run(trials):
    rows=[]
    for name,folder in DATASETS.items():
        meta,arrays,groups,blocks,names=load_dataset(name,folder)
        gyro,low=meta.gyro_log_rms.to_numpy(),meta.low_motion.to_numpy(bool)
        n=len(meta)
        for scenario in SCENARIOS:
            for trial in range(trials):
                rng=np.random.default_rng(917+trial)
                original=generate_encodings(rng,scenario,groups,blocks)
                tickets=rng.permutation(n)
                for world,encoding in enumerate([original,1-original]):
                    predictions=predict(observe(arrays,encoding),gyro,low,blocks,followup=True)
                    selections={}
                    for method in METHODS:
                        p=predictions[method]
                        order=np.lexsort((tickets,p['distance'],-p['agreement']))
                        rank=np.empty(n,int);rank[order]=np.arange(n)+1
                        selections[method]={label:rank<=rounded(n*num,den) for label,(num,den) in POINTS.items()}
                    basewrong=predictions['record_A']['convert']!=encoding.astype(bool)
                    for method in METHODS:
                        p=predictions[method];wrong=p['convert']!=encoding.astype(bool)
                        for point,selected in selections[method].items():
                            stat=measure(meta,encoding,wrong,selected,basewrong,selections['record_A'][point],groups,blocks,p)
                            rows.append(dict(dataset=name,scenario=scenario,trial=trial,world=world,method=method,point=point,
                                             available_nonlow=int((~low).sum()),**stat))
        print(name,'coverage finished',flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(DEST/'trials.csv',index=False)
    keys=['dataset','scenario','trial','method','point']
    paired=frame.drop(columns='world').groupby(keys).sum(numeric_only=True).reset_index()
    paired.to_csv(DEST/'paired_trials.csv',index=False)
    values=[c for c in paired if c not in keys]
    summary=paired.groupby(['dataset','scenario','method','point'])[values].agg(['median','min','max'])
    summary.columns=[f'{name}_{stat}' for name,stat in summary.columns]
    summary.reset_index().to_csv(DEST/'summary.csv',index=False)
    # Same previously evaluated budget must match saved results for the first 30 trials.
    previous=pd.read_csv(HERE/'followup/paired_trials.csv').query("point=='file_budget'")
    current=paired.query("point=='primary_13_of_17' and trial<30").copy();current['point']='file_budget'
    matches=current.merge(previous,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    for col in ['wrong','si_wrong','g_wrong','automatic','review_files','review_bundles','low_wrong']:
        assert np.array_equal(matches[col+'_new'],matches[col+'_old']),col
    (DEST/'run_config.json').write_text(json.dumps(dict(trials=trials,seed_start=917,scenarios=SCENARIOS,methods=METHODS,
        points=POINTS,prior_budget_rows_matched=len(matches),new_rule_or_training=False),indent=2)+'\n')
    show=summary.reset_index().query("dataset=='HAR_PMD'")
    print(show[['scenario','point','method','automatic_median','low_auto_median','wrong_median','wrong_min','wrong_max','si_wrong_median','g_wrong_median','review_files_median']].to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=100)
    run(ap.parse_args().trials)
