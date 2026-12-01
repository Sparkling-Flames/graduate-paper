"""Route later records to one cross-platform classifier using archived 12-second unit decisions."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "classifier"))
from classify import load_private
from extract import feature_function, G, stem
from select_records import members


def times_after_opening(cache, sample, votes):
    openings = pd.read_csv(cache / "selected.csv").query("selection == 'opening'").set_index("person_order")
    keep = []
    with ZipFile(cache / "features.zip") as archive:
        files = members(archive)
        for person, group in sample.groupby("person"):
            if person not in votes.index:
                continue
            uid = group.iloc[0].uid
            key = "raw_acc:magnitude_stats:mean"
            table = pd.read_csv(archive.open(files[uid]), compression="gzip", usecols=["timestamp", key])
            opening = openings.loc[person]
            row = table.iloc[int(opening.feature_row)]
            assert np.isclose(row[key], opening.published_feature)
            keep.extend(group.index[group.timestamp >= row.timestamp + 60])
    return keep


def run(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    meta, x, _ = load_private(cache)
    decisions = pd.read_csv(HERE.parent / "imu_intake_audit/extrasensory/native_decisions.csv")
    assert not decisions.duplicated(["person_order","method"]).any()
    votes = decisions.pivot(index="person_order", columns="method", values="convert")
    later = times_after_opening(cache, sample, votes)
    features = feature_function(cache)
    labels = sorted(meta.label.unique())
    replay = pd.read_csv(HERE / 'classifier/predictions.csv')
    details, summary = [], []
    for os in ["android", "iphone"]:
        train = meta.platform.ne(os)
        subset = meta[~train & meta.record.isin(later)].copy()
        keep_raw = x["native"][subset.index]
        known_g = x["common_g"][subset.index]
        divided = known_g.copy()
        if os == "iphone":
            # Actual iOS is already in g. Recompute the wrong conversion only if a rule selected it.
            needed = subset.person.map((~votes).any(axis=1))
            for rec, group in subset[needed].groupby("record"):
                src = sample.loc[rec]
                raw = pd.read_csv(cache / "attoumi_raw" / (stem(src.person, src.timestamp)+"_acc.dat"),
                                  sep=" ", header=None).iloc[:, 1:] / G
                raw.columns = ["X","Y","Z"]
                for i in group.itertuples():
                    start = 200 * i.win
                    divided[subset.index.get_loc(i.Index), :66] = features(raw, start, start+200).iloc[0]
        model = ExtraTreesClassifier(n_estimators=8, criterion="entropy", class_weight="balanced",
                                     max_features="sqrt", random_state=1)
        model.fit(x["common_g"][train], meta.label[train])
        pred_keep = model.predict(keep_raw)
        pred_div = model.predict(divided)
        ref = model.predict(known_g)
        same_windows = subset[["record","win"]].merge(
            replay.loc[replay.split.eq("to_"+os), ["record","win","common_g"]],
            how="left", on=["record","win"], validate="one_to_one", sort=False)
        assert np.array_equal(ref, same_windows.common_g)
        assert np.array_equal(ref, pred_keep if os == "iphone" else pred_div)
        plans = {"keep_native": np.ones(len(subset), dtype=bool),
                 "source_lookup": np.full(len(subset), os=="iphone")}
        for method in votes:
            plans[method] = subset.person.map(votes[method]).to_numpy(dtype=bool)
        for method, keep in plans.items():
            # Only operationally requested iOS divisions were computed above.
            pred = np.where(keep, pred_keep, pred_div)
            correct, ref_correct = pred == subset.label, ref == subset.label
            n_correct_units = subset.loc[keep == (os == "iphone"), "person"].nunique()
            summary.append(dict(target=os, method=method, people=subset.person.nunique(),
                                correct_unit_people=n_correct_units, recordings=subset.record.nunique(),
                                windows=len(subset), correct=int(correct.sum()), accuracy=correct.mean(),
                                macro_f1_15=f1_score(subset.label,pred,labels=labels,average="macro",zero_division=0),
                                corrected_vs_lookup=int((correct & ~ref_correct).sum()),
                                introduced_vs_lookup=int((~correct & ref_correct).sum())))
            for person, positions in subset.groupby("person").indices.items():
                details.append(dict(target=os, method=method, person=person, windows=len(positions),
                                    kept_native=bool(keep[positions][0]), correct=int(correct.iloc[positions].sum())))
    pd.DataFrame(summary).to_csv(HERE / "calibrated_transfer.csv",index=False)
    pd.DataFrame(details).to_csv(HERE / "calibrated_people.csv",index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
