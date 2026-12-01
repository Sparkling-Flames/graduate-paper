"""Controlled downstream consequence of the documented platform scale in ExtraSensory."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from samples import HERE, MAG, platform_map

STD = "raw_acc:magnitude_stats:std"
SIT = "label:SITTING"
WALK = "label:FIX_walking"
G = 9.80665


def read_inputs(cache):
    platforms = platform_map(cache)
    with ZipFile(cache/"partition.zip") as z:
        folds = {uid:int(name.split("fold_")[-1].split("_")[0])
                 for name in z.namelist() if "_test_" in name for uid in z.read(name).decode().split()}
    openings = pd.read_csv(cache/"selected.csv").query("selection=='opening'").set_index("person_order")
    records, checks = [], []
    with ZipFile(cache/"features.zip") as z:
        for person,name in enumerate(sorted(z.namelist()),1):
            uid = name.split(".")[0]
            with z.open(name) as f:
                d = pd.read_csv(f, compression="gzip", usecols=["timestamp",MAG,STD,SIT,WALK])
            # This source row was selected by participant and timestamp before scoring.
            matched = d.iloc[int(openings.loc[person,"feature_row"])]
            assert np.isclose(matched[MAG],openings.loc[person,"published_feature"],rtol=0,atol=1e-12)
            raw = np.loadtxt(cache/f"{person:02}_opening_raw_acc.dat")
            native = np.linalg.norm(raw[:,1:],axis=1)
            factor = G if platforms[uid]=="android" else 1
            for col,stat in [(MAG,native.mean()),(STD,native.std())]:
                released = matched[col]
                checks.append(dict(person_order=person,feature=col,source_replay=stat,
                                   reconstructed=released*factor))
            keep = (d[SIT].eq(1)^d[WALK].eq(1)) & np.isfinite(d[[MAG,STD]]).all(axis=1) & d[MAG].gt(0)
            valid = d.loc[keep,[MAG,STD]].copy()
            valid["walking"] = d.loc[keep,WALK].eq(1)
            valid["after_opening"] = d.loc[keep,"timestamp"] > matched.timestamp
            valid["person"],valid["fold"],valid["platform"] = person,folds[uid],platforms[uid]
            records.append(valid)
    checks=pd.DataFrame(checks)
    checks.to_csv(HERE/"activity_feature_checks.csv",index=False)
    print(checks.assign(relative_difference=(checks.reconstructed-checks.source_replay).abs()/
                        checks.source_replay.abs().clip(1e-12)).groupby("feature").relative_difference.max())
    return pd.concat(records,ignore_index=True)


def train_model(x,y):
    model=ExtraTreesClassifier(n_estimators=64,max_depth=8,min_samples_leaf=12,
                               class_weight="balanced",random_state=917,n_jobs=4)
    return model.fit(x,y)


def record_result(d,test,prediction,scheme,view):
    out=d.loc[test,["person","platform","walking"]].copy()
    out["right"]=prediction==out.walking
    by=out.groupby(["person","platform","walking"]).right.agg(["sum","size"]).reset_index()
    return by.assign(scheme=scheme,view=view)


def run(cache):
    d=read_inputs(cache)
    groups = [("mixed_people",d.fold.ne(k),d.fold.eq(k)) for k in range(5)]
    for os in ("iphone","android"):
        groups.append(("train_"+os,d.platform.eq(os),d.platform.ne(os)))
    common = d[[MAG,STD]].to_numpy()
    original_scale = common * np.where(d.platform.eq("android"),G,1)[:,None]
    views = {"native_scale_reconstructed":original_scale,"common_g":common,
             "unitless_sd_over_mean":common[:,1:2]/common[:,0:1]}
    counts=[]
    for scheme,train,test in groups:
        assert not set(d.person[train]) & set(d.person[test])
        for view,x in views.items():
            model=train_model(x[train],d.walking[train])
            counts.append(record_result(d,test,model.predict(x[test]),scheme,view))
    decisions=pd.read_csv(HERE/"native_decisions.csv").pivot(index="person_order",columns="method",values="convert")
    for os in ("iphone","android"):
        train=d.platform.eq(os)
        test=d.platform.ne(os) & d.person.isin(decisions.index) & d.after_opening
        scheme="calibrated_train_"+os
        model=train_model(common[train],d.walking[train])
        # All comparisons use the very same source model and future target rows.
        target_native=original_scale[test]
        for name,x in [("keep_native_numbers",target_native),("source_table",common[test])]:
            counts.append(record_result(d,test,model.predict(x),scheme,name))
        for method in decisions:
            vote=d.loc[test,"person"].map(decisions[method]).to_numpy()
            converted=target_native / np.where(vote,1.,G)[:,None]
            counts.append(record_result(d,test,model.predict(converted),scheme,method))
        ratio=views["unitless_sd_over_mean"]
        unitless_model=train_model(ratio[train],d.walking[train])
        counts.append(record_result(d,test,unitless_model.predict(ratio[test]),scheme,"unitless_sd_over_mean"))
    counts=pd.concat(counts,ignore_index=True).rename(columns={"sum":"right","size":"rows"})
    counts.to_csv(HERE/"activity_person_counts.csv",index=False)
    summary=[]
    for (scheme,view),sub in counts.groupby(["scheme","view"]):
        cls=sub.groupby("walking")[["right","rows"]].sum()
        recall=cls.right/cls.rows
        # Equal-person average of within-person balanced accuracy, for those with both labels.
        by=sub.assign(recall=sub.right/sub.rows).pivot(index="person",columns="walking",values="recall").dropna()
        summary.append(dict(scheme=scheme,view=view,people=sub.person.nunique(),rows=sub.rows.sum(),
                            sit_recall=recall.loc[False],walk_recall=recall.loc[True],
                            balanced_accuracy=recall.mean(),both_labels_people=len(by),
                            equal_person_balanced_accuracy=by.mean(axis=1).mean()))
    table=pd.DataFrame(summary)
    table.to_csv(HERE/"activity_summary.csv",index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    run(parser.parse_args().cache)
