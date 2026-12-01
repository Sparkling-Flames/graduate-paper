"""Run the frozen source rules on the original and three-second centered features."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from features import HERE, ROOT, JOURNAL, module

POINTS={"13of17":(13,17),"90pct":(9,10),"95pct":(95,100),"all":(1,1)}
RULES=("record_A","low_motion_borrow","low_motion_defer","guarded_low_borrow")
METHODS={"A":"paired_ratio","B":"separate_medians"}


def pivot(d, names):
    arrays={}
    for k,method in METHODS.items():
        g=d[d.method.eq(method)]
        arrays[k]={f:g.pivot(index="record",columns="encoding",values=f).loc[names,["SI","g"]].to_numpy()
                   for f in ["stat","source_ref","distance","agree_subgroups","choice"]}
    return arrays


def ranks(key,dist,tickets):
    order=np.lexsort((tickets,dist,-key))
    return np.argsort(order)


def main(expansion):
    cloud=module(expansion/"source_groups/run.py")
    cloud.JOURNAL=JOURNAL
    meta,base,_,_,_=cloud.load_dataset("HAR_PMD","har_pmd/results")
    subset=pd.read_csv(expansion/"raw_mechanism/cohort.csv").query("status=='eligible'")
    is216=meta.record.isin(subset.record).to_numpy()
    assert is216.sum()==216
    views={"original":base,"centered":pivot(pd.read_csv(HERE/"centered_features.csv.gz"),meta.record)}
    fitted=pd.read_csv(ROOT/"studies/codex7_20261201/waveform_predictions.csv.gz").query("target=='HAR-PMD'")
    tree={}
    for (family,sensor),g in fitted.groupby(["source","sensors"]):
        tree[f"{family}_{sensor}"]={c:g.pivot(index="record",columns="g",values=c).loc[meta.record,[0,1]].to_numpy()
                                    for c in ("p_g","agreement","margin")}
    tables,changes=[],[]
    for label,idx in [("all1308",np.arange(len(meta))),("previous216",np.flatnonzero(is216)),("other1092",np.flatnonzero(~is216))]:
        m=meta.iloc[idx]
        n=len(m)
        gid=np.unique(m.bundle,return_inverse=True)[1]
        blocks=[np.flatnonzero(gid==i) for i in range(gid.max()+1)]
        gyro=m.gyro_log_rms.to_numpy()
        low=m.low_motion.to_numpy(bool)
        name=m.record.to_numpy()
        by_view={v:{k:{f:a[idx] for f,a in x.items()} for k,x in arr.items()} for v,arr in views.items()}
        for scenario in ("shared","exception_10pct"):
            for trial in range(100):
                rng=np.random.default_rng(917+trial)
                declared=np.random.default_rng(917+trial).integers(0,2,size=len(blocks))[gid]
                actual=cloud.generate_encodings(rng,scenario,gid,blocks)
                tickets=rng.permutation(n)
                for world,truth in enumerate([actual,1-actual]):
                    pred={}
                    for view,arr in by_view.items():
                        methods=cloud.predict(cloud.observe(arr,truth),gyro,low,blocks,followup=True)
                        for method in RULES:
                            p=methods[method]
                            pred[view,method]=(p["convert"]!=truth,ranks(p["agreement"],p["distance"],tickets))
                    for method,data in tree.items():
                        pred["tree",method]=((data["p_g"][idx,truth]>.5)!=truth,
                          ranks(data["agreement"][idx,truth],-data["margin"][idx,truth],tickets))
                    pred["metadata","group_default"]=((declared if world==0 else 1-declared)!=truth,tickets)
                    for point,(num,den) in POINTS.items():
                        k=cloud.rounded(n*num,den)
                        for (view,method),(wrong,rank) in pred.items():
                            selected=rank<k
                            err=wrong&selected
                            refview=view if view in views else "original"
                            baseline,base_rank=pred[refview,"record_A"]
                            base_err=baseline&(base_rank<k)
                            rows=dict(cohort=label,scenario=scenario,trial=trial,world=world,point=point,view=view,method=method,
                                auto=k,wrong=err.sum(),si_wrong=(err&(truth==0)).sum(),g_wrong=(err&(truth==1)).sum(),
                                corrected_on_auto=(baseline&~wrong&selected).sum(),damaged_on_auto=(~baseline&err).sum(),
                                avoided_auto_error=(base_err&~err).sum(),added_auto_error=(~base_err&err).sum())
                            tables.append(rows)
                            if label=="all1308" and scenario=="exception_10pct" and point=="95pct" and method in ("record_A","low_motion_borrow"):
                                contrast=pred["original","record_A"] if method=="record_A" else pred[view,"record_A"]
                                for event,mask in [
                                    ("corrected_on_auto",contrast[0]&~wrong&selected),
                                    ("damaged_on_auto",~contrast[0]&err),
                                    ("error_moved_to_review",(contrast[0]&(contrast[1]<k))&~selected),
                                    ("review_moved_to_error",(contrast[1]>=k)&err)]:
                                    changes.extend((trial,world,view,method,event,name[j],int(truth[j])) for j in np.flatnonzero(mask))
        print(label,"completed",flush=True)
    d=pd.DataFrame(tables)
    keys=["cohort","scenario","trial","point","view","method"]
    totals=d.drop(columns="world").groupby(keys).sum(numeric_only=True).reset_index()
    totals.to_csv(HERE/"paired_trials.csv.gz",index=False)
    pd.DataFrame(changes,columns=["trial","world","view","method","event","record","is_g"]).to_csv(HERE/"change_records_95.csv.gz",index=False)
    group=[c for c in keys if c!="trial"]
    metrics=[c for c in totals if c not in keys]
    summary=totals.groupby(group)[metrics].agg(["median","min","max"])
    summary.columns=["_".join(k) for k in summary.columns]
    summary.to_csv(HERE/"summary.csv")
    wide=totals.query("view in ['original','centered'] and method in ['record_A','low_motion_borrow']").pivot(
        index=["cohort","scenario","trial","point"],columns=["view","method"],values="wrong")
    inter=pd.DataFrame(index=wide.index)
    for v in views:
        inter["benefit_"+v]=wide[v,"record_A"]-wide[v,"low_motion_borrow"]
    inter["change_in_borrowing_benefit"]=inter.benefit_centered-inter.benefit_original
    inter["center_benefit_without_borrow"]=wide["original","record_A"]-wide["centered","record_A"]
    inter["center_benefit_with_borrow"]=wide["original","low_motion_borrow"]-wide["centered","low_motion_borrow"]
    inter.to_csv(HERE/"interaction_trials.csv.gz")
    inter.groupby(["cohort","scenario","point"]).agg(["median","min","max"]).to_csv(HERE/"interaction.csv")
    expected=pd.read_csv(expansion/"source_groups/followup/high_coverage/paired_trials.csv").query("dataset=='HAR_PMD' and method in @RULES").copy()
    expected.point=expected.point.map(dict(primary_13_of_17="13of17",coverage_90="90pct",coverage_95="95pct",coverage_100="all"))
    chk=totals.query("cohort=='all1308' and view=='original'").merge(expected,on=["scenario","trial","method","point"],validate="one_to_one",suffixes=("","_old"))
    assert len(chk)==3200
    for col in ("wrong","si_wrong","g_wrong"):
        assert chk[col].eq(chk[col+"_old"]).all(),col
    print("Replicated all 3200 archived trial/coverage/method/scenario counts.")
    print(summary.reset_index().query("cohort=='all1308' and scenario=='exception_10pct' and point=='95pct'")[["view","method","wrong_median","wrong_min","wrong_max","corrected_on_auto_median","damaged_on_auto_median"]].to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--expansion",type=Path,default=ROOT/"studies/journal_expansion_20261201")
    main(ap.parse_args().expansion)
