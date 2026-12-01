"""Evaluate both unit conventions on identical splits. Outputs omit UUIDs, timestamps and coordinates."""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from extract import stem
from select_records import members, combinations

HERE = Path(__file__).resolve().parent
# Each 3-axis statistic occupies three adjacent columns in the author's notebook.
INVARIANT = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in [8, 9, 13, 14, 21]])


def load_private(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    info, raw, common, context, selection = [], [], [], [], []
    with ZipFile(cache / "partition.zip") as z:
        folds = {uid: int(re.search(r"fold_(\d+)", n)[1])
                 for n in z.namelist() if "_test_" in n for uid in z.read(n).decode().split()}
    with ZipFile(cache / "locations.zip") as z:
        locs = members(z)
        for uid, group in sample.groupby("uid"):
            gps = pd.read_csv(z.open(locs[uid]), compression="gzip").set_index("timestamp").latitude
            for record, row in group.iterrows():
                name = stem(row.person, row.timestamp)
                f = cache / "attoumi_features" / (name + ".npz")
                with np.load(f) as d:
                    n, c = d["native"], d["common"]
                    ctx = np.r_[d["mfcc"], gps.at[row.timestamp]]
                    assert len(ctx) == 53
                    usable_n = np.isfinite(n).all(axis=1) & np.isfinite(ctx).all()
                    usable_c = np.isfinite(c).all(axis=1) & np.isfinite(ctx).all()
                    usable = usable_n & usable_c
                    selection.append([row.platform, row.person, row.classe, record, int(d["raw_samples"]),
                                      len(usable), int(usable.sum()), int((usable_n != usable_c).sum())])
                    for i in np.flatnonzero(usable):
                        raw.append(n[i])
                        common.append(c[i])
                        context.append(ctx)
                        info.append([row.person,row.platform,record,i,row.classe,folds[uid],d["spans"][i]])
    meta = pd.DataFrame(info, columns=["person","platform","record","win","label","fold","span_seconds"])
    raw, common, context = map(np.stack, [raw, common, context])
    X = {"native": np.c_[raw,context], "common_g": np.c_[common,context],
         "context_only": context, "native_acc_only": raw, "common_g_acc_only": common,
         "invariant_plus_context": np.c_[raw[:,INVARIANT],context]}
    selected = pd.DataFrame(selection, columns=["platform","person","label","record","samples","windows","usable","unit_differential_missing"])
    return meta, X, selected


def split_sets(d):
    idx = np.arange(len(d))
    train, test = train_test_split(idx, test_size=.3, stratify=d.label, random_state=42)
    yield "random_rows", train, test
    rec = d.drop_duplicates("record")
    a, b = train_test_split(rec.record, test_size=.3, stratify=rec.label, random_state=42)
    yield "group_recordings", idx[d.record.isin(a)], idx[d.record.isin(b)]
    for fold in sorted(d.fold.unique()):
        test = d.fold == fold
        yield f"official_fold_{fold}", idx[~test], idx[test]
    for target in ("android","iphone"):
        test = d.platform == target
        yield "to_"+target, idx[~test], idx[test]


def metric(cm):
    correct = np.trace(cm, axis1=-2, axis2=-1)
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    totals = cm.sum(-2) + cm.sum(-1)
    f1 = np.divide(2 * diagonal, totals, where=totals>0, out=np.zeros(totals.shape))
    return correct / cm.sum(axis=(-1,-2)), f1.mean(-1)


def evaluate(cache):
    d, inputs, selected = load_private(cache)
    labels = sorted(combinations(cache).values())
    selected.to_csv(HERE / "record_support.csv", index=False)
    predictions, models = [], []
    for split, train, test in split_sets(d):
        sub = d.iloc[test].copy()
        sub["split"] = split
        sub["sibling_in_train"] = sub.record.isin(d.record.iloc[train])
        assert set(train).isdisjoint(test)
        for method, features in inputs.items():
            # monotonic_cst=None on new sklearn is the old unconstrained default.
            clf = ExtraTreesClassifier(n_estimators=8, criterion="entropy", random_state=1,
                                       max_features="sqrt", class_weight="balanced")
            clf.fit(features[train], d.label.iloc[train])
            sub[method] = clf.predict(features[test])
        predictions.append(sub)
        models.append(dict(split=split, train_windows=len(train), test_windows=len(test),
                           train_people=d.person.iloc[train].nunique(), test_people=sub.person.nunique(),
                           train_records=d.record.iloc[train].nunique(), test_records=sub.record.nunique(),
                           train_classes=d.label.iloc[train].nunique(), test_classes=sub.label.nunique(),
                           sibling_in_train=int(sub.sibling_in_train.sum())))
    pd.DataFrame(models).to_csv(HERE / "splits.csv", index=False)
    p = pd.concat(predictions, ignore_index=True)
    assert not p[p.split.str.startswith("official")].duplicated(["record","win"]).any()
    p.drop(columns="span_seconds").to_csv(HERE / "predictions.csv",index=False)
    siblings = []
    for overlap, grp in p[p.split == "random_rows"].groupby("sibling_in_train"):
        for method in inputs:
            siblings.append(dict(sibling_in_train=overlap, method=method, windows=len(grp),
                                 recordings=grp.record.nunique(), correct=int((grp.label == grp[method]).sum())))
    pd.DataFrame(siblings).to_csv(HERE / "sibling_correct.csv", index=False)
    official = p[p.split.str.startswith("official_fold")].copy()
    assert len(official) == len(d)
    official["split"] = "official_pooled"
    p = pd.concat([p, official])
    summaries, changes = [], []
    for split, grp in p.groupby("split", sort=False):
        subjects = sorted(grp.person.unique())
        rng = np.random.default_rng(9171)
        weights = rng.multinomial(len(subjects), np.ones(len(subjects))/len(subjects), size=2000)
        paired = {}
        for method in inputs:
            mats = np.stack([confusion_matrix(s.label,s[method],labels=labels) for _,s in grp.groupby("person",sort=True)])
            acc, macro = metric(mats.sum(0))
            summaries.append(dict(split=split, method=method, n=len(grp), subjects=len(subjects),
                                  correct=int(np.trace(mats.sum(0))), accuracy=acc, macro_f1_15=macro,
                                  subject_equal_accuracy=metric(mats)[0].mean()))
            if method in ["native","common_g"]:
                boot = np.einsum("bs,sjk->bjk",weights,mats)
                paired[method] = np.column_stack(metric(boot))
        diff = paired["common_g"] - paired["native"]
        interval = np.quantile(diff,[.025,.975],axis=0)
        old, new = grp.native == grp.label, grp.common_g == grp.label
        changes.append(dict(split=split, native_errors=int((~old).sum()), common_g_errors=int((~new).sum()),
                            corrected=int((~old & new).sum()), introduced=int((old & ~new).sum()),
                            both_wrong=int((~old & ~new).sum()), changed=int((grp.native != grp.common_g).sum()),
                            delta_acc_low=interval[0,0], delta_acc_high=interval[1,0],
                            delta_macro_f1_low=interval[0,1], delta_macro_f1_high=interval[1,1]))
    pd.DataFrame(summaries).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(changes).to_csv(HERE/"paired_changes.csv",index=False)
    d.groupby("platform").span_seconds.quantile([0,.25,.5,.75,1]).rename_axis(["platform","quantile"]).rename("seconds").to_csv(HERE/"window_spans.csv")
    print(pd.DataFrame(summaries).pivot(index="split",columns="method",values="macro_f1_15").round(4))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    evaluate(parser.parse_args().cache)
