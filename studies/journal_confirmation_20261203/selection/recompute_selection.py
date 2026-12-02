"""Post-hoc audit of archived nested-selection predictions; never fits a new model.

Usage: python recompute_selection.py --repo ../graduate-review --out .
All uncertainty calculations hold the recorded fitted models and chosen policies
fixed. Seeds describe fitting randomness, not independent data replications.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

MODES = ("native", "common_g", "rms")
SHL_MODES = ("published", "converted", "rms")
POLICIES = (*MODES, "select_same", "select_other")
SHL_POLICIES = (*SHL_MODES, "select_seen", "select_unseen")
USED = set()
CHECKS = []


def read_csv(path):
    USED.add(path)
    return pd.read_csv(path)


def read_npz(path):
    USED.add(path)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.10f")


def f1_classes(y, p, labels):
    return 100 * f1_score(y, p, labels=labels, average=None, zero_division=0)


def seed_scores(y, p, labels):
    return np.array([f1_classes(y, q, labels).mean() for q in p])


def mean_score(y, p, labels):
    return seed_scores(y, p, labels).mean()


def paired_counts(y, first, second):
    return dict(mean_changed_labels=float(np.mean(np.sum(first != second, axis=-1))),
                mean_wrong_to_correct=float(np.mean(np.sum((first != y) & (second == y), axis=-1))),
                mean_correct_to_wrong=float(np.mean(np.sum((first == y) & (second != y), axis=-1))),
                unique_targets_changed_any_seed=int(np.any(first != second, axis=0).sum()))


def cluster_curves(y, predictions, groups, labels, draws=2000):
    """Pooled macro F1 after paired cluster resampling, averaged over fixed seeds."""
    _, gi = np.unique(groups, return_inverse=True)
    n = gi.max() + 1
    remap = {int(v): i for i, v in enumerate(labels)}
    y2 = np.array([remap[int(v)] for v in y])
    c = len(labels)
    weights = np.random.default_rng(2718).multinomial(n, np.full(n, 1 / n), size=draws)
    results = []
    for policy in predictions:
        curve = np.zeros(draws)
        for p in policy:
            p2 = np.array([remap[int(v)] for v in p])
            correct = y2 == p2
            truth = np.bincount(gi * c + y2, minlength=n * c).reshape(n, c)
            pred = np.bincount(gi * c + p2, minlength=n * c).reshape(n, c)
            tp = np.bincount(gi[correct] * c + y2[correct], minlength=n * c).reshape(n, c)
            denom = weights @ (truth + pred)
            each_class = np.divide(200 * (weights @ tp), denom, out=np.zeros_like(denom, float), where=denom > 0)
            curve += each_class.mean(axis=1) / len(policy)
        results.append(curve)
    true_support = np.bincount(gi * c + y2, minlength=n * c).reshape(n, c)
    missing = ((weights @ true_support) == 0).any(axis=1)
    return np.array(results), dict(clusters=int(n), draws=draws,
                                  draws_missing_any_truth_class=int(missing.sum()))


def compare_rows(y, p, names, labels, pairs, curves=None, metadata=None):
    metadata = metadata or {}
    scores = np.array([seed_scores(y, a, labels) for a in p])
    rows = []
    for a, b in pairs:
        d = scores[a] - scores[b]
        row = dict(**metadata, policy=names[a], comparison=names[b],
                   policy_f1_pct=float(scores[a].mean()), comparison_f1_pct=float(scores[b].mean()),
                   delta_pp=float(d.mean()), seed_delta_sd_pp=float(d.std(ddof=1)),
                   seed_delta_min_pp=float(d.min()), seed_delta_max_pp=float(d.max()),
                   positive_seeds=int((d > 1e-12).sum()), equal_seeds=int((abs(d) <= 1e-12).sum()),
                   negative_seeds=int((d < -1e-12).sum()), windows=len(y),
                   **paired_counts(y, p[b], p[a]))
        if curves is not None:
            row.update(zip(("conditional_cluster_low_pp", "conditional_cluster_high_pp"),
                           np.percentile(curves[a] - curves[b], [2.5, 97.5])))
        rows.append(row)
    return rows


def support_rows(index, cls, groupcols, data):
    out = []
    for col in groupcols:
        for (group, label), g in index.groupby([col, cls], sort=True):
            out.append(dict(dataset=data, grouping=col, group=str(group), label=int(label), windows=len(g)))
    return out


def extrasensory(repo, out):
    d = repo / "studies/imu_next/outer_record_choice_20261203"
    z = read_npz(d / "outer_predictions.npz")
    y, p = z["truth"], z["predictions"]
    labels = np.arange(len(z["label_names"]))
    idx = read_csv(d / "test_index.csv")
    orig = read_csv(d / "pooled.csv")
    old_effects = read_csv(d / "effects.csv")
    inner = read_csv(d / "scores.csv")
    choices = read_csv(d / "choices.csv")
    np.testing.assert_array_equal(y, idx.class_id)
    np.testing.assert_array_equal(z["person"], idx.person)
    np.testing.assert_array_equal(z["record"], idx.record)
    assert p.shape == (5, 20, 2493)
    assert (idx.groupby("record").size() == 3).all()
    assert (idx.groupby("record")[["person", "class_id", "outer_fold"]].nunique() == 1).all().all()
    assert (idx.groupby(["person", "class_id"]).size() == 9).all()
    assert (idx.groupby(["person", "class_id", "outer_fold"]).size() == 3).all()
    score = np.array([mean_score(y, a, labels) for a in p])
    np.testing.assert_allclose(score, orig.outer_macro_f1_pct, atol=1e-10, rtol=0)
    curves, ci_meta = cluster_curves(y, p, idx.person, labels)
    pairs = [(4, 3), (4, 0), (4, 1), (4, 2), (1, 0), (2, 0)]
    comp = compare_rows(y, p, POLICIES, labels, pairs, curves,
                        dict(dataset="ExtraSensory", **ci_meta))
    save(out, "extrasensory_policy_comparisons", comp)
    for row in old_effects.itertuples():
        a, b = POLICIES.index(row.policy), POLICIES.index(row.comparison)
        np.testing.assert_allclose([score[a]-score[b], *np.percentile(curves[a]-curves[b], [2.5,97.5])],
                                   [row.delta_pp, row.low_pp, row.high_pp], atol=1e-10, rtol=0)
    fold_rows, choice_rows, seed_picks = [], [], []
    alt = np.empty((4,20,len(y)), dtype=p.dtype)
    for fold in range(3):
        mask = idx.outer_fold.eq(fold).to_numpy()
        frame = inner.loc[inner.fold.eq(fold)]
        means = frame.groupby("mode")[["inner_same_pct","inner_other_pct","outer_pct"]].mean().loc[list(MODES)]
        for m, mode in enumerate(MODES):
            np.testing.assert_allclose(seed_scores(y[mask],p[m][:,mask],labels),
                                       frame.loc[frame["mode"].eq(mode)].sort_values("seed").outer_pct,
                                       atol=1e-10, rtol=0)
            fold_rows.append(dict(fold=fold, mode=mode, **means.loc[mode].to_dict(),
                                  test_windows=int(mask.sum()), test_records=int(idx.loc[mask,"record"].nunique())))
        for side, field in enumerate(("inner_same_pct","inner_other_pct")):
            values = means[field].to_numpy()
            pick = int(np.argmax(values))
            recorded = choices.loc[choices.fold.eq(fold) & choices.validation.eq(("same","other")[side])].iloc[0]
            assert recorded.choice == MODES[pick]
            np.testing.assert_array_equal(p[3+side][:,mask], p[pick][:,mask])
            order = np.argsort(-values, kind="stable")
            choice_rows.append(dict(fold=fold, validation=("same","other")[side], choice=MODES[pick],
                                    inner_margin_to_second_pp=values[order[0]]-values[order[1]],
                                    outer_best=MODES[int(np.argmax(means.outer_pct))],
                                    chosen_outer_pct=means.outer_pct.iloc[pick],
                                    outer_gap_to_best_pp=means.outer_pct.iloc[pick]-means.outer_pct.max()))
            simpler = int(np.argmax(values[:2]))
            alt[side][:,mask] = p[simpler][:,mask]
            by_seed = frame.pivot(index="seed",columns="mode",values=field).loc[:,list(MODES)].to_numpy()
            sp = by_seed.argmax(axis=1)
            for m,mode in enumerate(MODES):
                seed_picks.append(dict(fold=fold,validation=("same","other")[side],mode=mode,
                                       selection_count=int((sp==m).sum()), seeds=20))
            for k, pick_k in enumerate(sp):
                alt[2+side,k,mask] = p[pick_k,k,mask]
    save(out,"extrasensory_fold_scores",fold_rows)
    save(out,"extrasensory_choices",choice_rows)
    save(out,"extrasensory_inner_seed_choices",seed_picks)
    extended_names=(*POLICIES,"two_candidate_select_same","two_candidate_select_other",
                    "single_seed_select_same","single_seed_select_other")
    extended=np.concatenate([p,alt])
    extended_curves,_=cluster_curves(y,extended,idx.person,labels)
    save(out,"extrasensory_simpler_selection",compare_rows(y,extended,extended_names,labels,
         [(5,3),(6,4),(6,1),(7,3),(8,4),(8,1)],extended_curves,dict(posthoc=True)))
    by_class=np.array([[f1_classes(y,q,labels) for q in a] for a in p]).mean(axis=1)
    classes=[]
    for c,label in enumerate(z["label_names"]):
        rows=dict(class_id=c,label=str(label),windows=int((y==c).sum()),
                  people=int(idx.loc[idx.class_id.eq(c),"person"].nunique()))
        rows.update({name+"_f1_pct":by_class[j,c] for j,name in enumerate(POLICIES)})
        rows.update(other_minus_native_pp=by_class[4,c]-by_class[0,c],
                    g_minus_native_pp=by_class[1,c]-by_class[0,c],
                    other_minus_g_pp=by_class[4,c]-by_class[1,c],
                    contribution_to_overall_other_minus_g_pp=(by_class[4,c]-by_class[1,c])/len(labels))
        classes.append(rows)
    save(out,"extrasensory_class_gains",classes)
    people=[]; omissions=[]
    for person in sorted(idx.person.unique()):
        mask=idx.person.eq(person).to_numpy()
        groups=np.unique(y[mask])
        score_person=np.array([mean_score(y[mask],a[:,mask],groups) for a in p])
        people.append(dict(person=int(person),windows=int(mask.sum()),classes=len(groups),
                           native_present_class_f1_pct=score_person[0],common_g_present_class_f1_pct=score_person[1],
                           other_present_class_f1_pct=score_person[4],
                           other_minus_native_pp=score_person[4]-score_person[0],
                           other_minus_g_pp=score_person[4]-score_person[1],
                           **paired_counts(y[mask],p[1][:,mask],p[4][:,mask])))
        omissions.extend(compare_rows(y[~mask],p[:,:,~mask],POLICIES,labels,[(4,0),(4,1),(1,0)],
                                       metadata=dict(omitted_person=int(person),remaining_people=49)))
    save(out,"extrasensory_person_gains",people)
    save(out,"extrasensory_omit_test_person",omissions)
    save(out,"extrasensory_support",support_rows(idx,"class_id",["person","outer_fold"],"ExtraSensory"))
    CHECKS.append(dict(dataset="ExtraSensory",checks="All 180 outer seed scores, pooled scores, original intervals, selected predictions, and row grouping verified",**ci_meta))


def shl(repo,out,cohort):
    d=repo/"studies/imu_next/shl_natural_context_20261203"/cohort
    z=read_npz(d/"outer_predictions.npz")
    y,p=z["truth"],z["predictions"]
    labels=np.unique(y)
    idx=read_csv(d/"outer_index.csv")
    np.testing.assert_array_equal(y,idx.label)
    choices=read_csv(d/"choices.csv")
    orig=read_csv(d/"outer_scores.csv").set_index(["wifi","policy"])
    output=[];folds=[];group_rows=[];classrows=[];omissions=[]
    for row in choices.itertuples():
        values=np.array([row.published,row.converted,row.rms])
        choice=int(values.argmax())
        assert row.choice==SHL_MODES[choice]
        selected=3+(row.exposure=="unseen")
        mask=idx.fold.eq(row.fold).to_numpy()
        np.testing.assert_array_equal(p[row.wifi,selected][:,mask],p[row.wifi,choice][:,mask])
    for wifi in (0,1):
        for m,name in enumerate(SHL_POLICIES):
            np.testing.assert_allclose(mean_score(y,p[wifi,m],labels),orig.at[(wifi,name),"f1_pct"],atol=1e-10,rtol=0)
        curves, ci_meta=cluster_curves(y,p[wifi],idx.session.to_numpy(),labels)
        output.extend(compare_rows(y,p[wifi],SHL_POLICIES,labels,[(4,3),(4,0),(4,1),(4,2),(2,0),(1,0)],curves,
                      dict(cohort=cohort,wifi=wifi,uncertainty="conditional day-block resampling; descriptive only",**ci_meta)))
        for fold in sorted(idx.fold.unique()):
            mask=idx.fold.eq(fold).to_numpy()
            for m,name in enumerate(SHL_POLICIES):
                folds.append(dict(cohort=cohort,wifi=wifi,fold=int(fold),policy=name,
                                  f1_pct=mean_score(y[mask],p[wifi,m][:,mask],labels),windows=int(mask.sum())))
        groups={"session":idx.session.astype(str).to_numpy()}
        if cohort=="hips":groups["person"]=idx.session.str.split("_").str[0].to_numpy()
        for grouping,ids in groups.items():
            for group in sorted(set(ids)):
                mask=ids==group
                group_rows.extend(compare_rows(y[mask],p[wifi][:,:,mask],SHL_POLICIES,labels,
                                   [(4,3),(4,0),(4,2),(2,0)],metadata=dict(cohort=cohort,wifi=wifi,grouping=grouping,
                                   group=group,supported_classes=len(np.unique(y[mask])),label_denominator=len(labels))))
                omissions.extend(compare_rows(y[~mask],p[wifi][:,:,~mask],SHL_POLICIES,labels,[(4,3),(4,0),(2,0)],
                                 metadata=dict(cohort=cohort,wifi=wifi,grouping=grouping,omitted_group=group,
                                               supported_classes=len(np.unique(y[~mask])),label_denominator=len(labels))))
        cls=np.array([[f1_classes(y,q,labels) for q in policy] for policy in p[wifi]]).mean(axis=1)
        for j,c in enumerate(labels):
            classrows.append(dict(cohort=cohort,wifi=wifi,label=int(c),windows=int((y==c).sum()),
                                  **{name+"_f1_pct":cls[m,j] for m,name in enumerate(SHL_POLICIES)},
                                  unseen_minus_seen_pp=cls[4,j]-cls[3,j],rms_minus_published_pp=cls[2,j]-cls[0,j]))
    if cohort=="hips":np.testing.assert_array_equal(p[:,0],p[:,1])
    save(out,cohort+"_outer_comparisons",output)
    save(out,cohort+"_outer_folds",folds)
    save(out,cohort+"_outer_group_scores",group_rows)
    save(out,cohort+"_outer_omit_test_group",omissions)
    save(out,cohort+"_outer_classes",classrows)
    save(out,cohort+"_outer_support",support_rows(idx,"label",["session","fold"],cohort))
    CHECKS.append(dict(dataset=cohort,checks="Outer pooled scores, argmax choices, and selected prediction arrays verified",outer_windows=len(y),
                      outer_updates_inferred_from_code=len(y)//2,outer_days=idx.session.nunique()))
    shl_leave_day(d,out,cohort)


def shl_leave_day(d,out,cohort):
    z=read_npz(d/"paired_predictions.npz")
    y,p=z["truth"],z["predictions"]
    labels=np.unique(y)
    idx=read_csv(d/"test_support.csv")
    orig=read_csv(d/"leave_day_out.csv")
    np.testing.assert_array_equal(y,idx.label)
    assert (idx.groupby("pair").size()==2).all()
    assert (idx.groupby("pair")[["label","session"]].nunique()==1).all().all()
    rows=[];perday=[];perclass=[]
    for day in sorted(idx.session.unique()):
        keep=idx.session.ne(day).to_numpy()
        remaining=np.unique(y[keep])
        for wifi in (0,1):
            original=orig.loc[orig.omitted_session.astype(str).eq(str(day)) & orig.wifi.eq(wifi)].iloc[0]
            for name,ll in (("retained_truth_classes",remaining),("fixed_eight_classes",labels)):
                gains=[mean_score(y[keep],p[wifi,2,side][:,keep],ll)-mean_score(y[keep],p[wifi,0,side][:,keep],ll) for side in (0,1)]
                if name=="retained_truth_classes":
                    np.testing.assert_allclose(gains,[original.seen_gain,original.unseen_gain],atol=1e-10,rtol=0)
                rows.append(dict(cohort=cohort,omitted_session=str(day),wifi=wifi,metric=name,
                                 remaining_windows=int(keep.sum()),remaining_truth_classes=len(remaining),
                                 absent_labels="|".join(map(str,sorted(set(labels)-set(remaining)))),
                                 label_denominator=len(ll),seen_gain_pp=gains[0],unseen_gain_pp=gains[1],
                                 seen_minus_unseen_gain_pp=gains[0]-gains[1],refit=False))
            for side in (0,1):
                mask=~keep
                ll=np.unique(y[mask])
                a=mean_score(y[mask],p[wifi,0,side][:,mask],ll)
                b=mean_score(y[mask],p[wifi,2,side][:,mask],ll)
                perday.append(dict(cohort=cohort,session=str(day),wifi=wifi,exposure=("seen","unseen")[side],
                                   windows=int(mask.sum()),supported_classes=len(ll),published_f1_pct=a,rms_f1_pct=b,
                                   rms_gain_pp=b-a,metric="classes with true support in this day; descriptive",refit=False))
    for wifi,side in itertools.product((0,1),repeat=2):
        vals=np.array([[f1_classes(y,q,labels) for q in p[wifi,m,side]] for m in range(3)]).mean(axis=1)
        for j,c in enumerate(labels):
            perclass.append(dict(cohort=cohort,wifi=wifi,exposure=("seen","unseen")[side],label=int(c),windows=int((y==c).sum()),
                                 published_f1_pct=vals[0,j],converted_f1_pct=vals[1,j],rms_f1_pct=vals[2,j],rms_gain_pp=vals[2,j]-vals[0,j]))
    save(out,cohort+"_paired_leave_day_recomputed",rows)
    save(out,cohort+"_paired_individual_days",perday)
    save(out,cohort+"_paired_classes",perclass)
    save(out,cohort+"_paired_support",support_rows(idx,"label",["session"],cohort))
    CHECKS.append(dict(dataset=cohort,checks="All original leave-day-out rows reproduced; no refitting occurs",paired_seconds=len(y),
                      paired_updates=len(y),paired_pairs=idx.pair.nunique(),paired_days=idx.session.nunique()))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();args.repo=args.repo.resolve();args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    for folder, names in (("outer_record_choice_20261203", ("experiment.py", "protocol.md", "README.md")),
                          ("shl_natural_context_20261203", ("experiment.py", "sources.py", "protocol.md", "README.md"))):
        USED.update(args.repo/"studies/imu_next"/folder/name for name in names)
    with threadpool_limits(limits=1):
        extrasensory(args.repo,args.out)
        for cohort in ("hips","radio"):shl(args.repo,args.out,cohort)
    (args.out/"verification.json").write_text(json.dumps(CHECKS,indent=2,ensure_ascii=False)+"\n")
    manifest={"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.repo,text=True).strip(),
              "analysis":"post-hoc rescoring and routing of existing candidate predictions; no new training or data split",
              "python":sys.version,
              "packages":{name:importlib.metadata.version(name) for name in ("numpy","pandas","scikit-learn","threadpoolctl")},
              "inputs":[dict(path=str(f.relative_to(args.repo)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(USED)]}
    (args.out/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(CHECKS,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
