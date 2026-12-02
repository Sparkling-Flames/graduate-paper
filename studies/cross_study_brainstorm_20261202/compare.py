"""Exploratory links between measurements made on the same PAMAP2 windows and kitchen events."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DISCOVERY = HERE.parent / "journal_discovery_20261202"
PAIRS = DISCOVERY / "paired_devices"
KITCHEN = HERE.parent / "inverse_review_20261202" / "crosscheck"
sys.path.insert(0, str(PAIRS))
from test_pairs import stable_windows


def calibration(archive):
    with ZipFile(archive) as z:
        meta, wrist, ankle, _ = stable_windows(z)
    pred = pd.read_csv(PAIRS / "predictions.csv.gz")
    pd.testing.assert_frame_equal(meta, pred[meta.columns], check_dtype=False)
    alt = pd.read_csv(PAIRS / "third_predictions.csv.gz")
    pd.testing.assert_frame_equal(meta, alt[meta.columns], check_dtype=False)
    for data, name in [(pred, "sync_win"), (alt, "alternative_win")]:
        meta[name] = (data.true_prob > data.false_prob) + 0.5 * (data.true_prob == data.false_prob)
    g = 9.80665
    for sensor, raw in [("wrist", wrist), ("ankle", ankle)]:
        mags = np.linalg.norm(raw, axis=2)
        typical = np.median(mags, axis=1)
        meta[sensor + "_gravity_error_pct"] = 100 * abs(typical/g - 1)
        meta[sensor + "_both_units_ok"] = (typical > np.sqrt(g)) & (typical/g < np.sqrt(g))
    meta["motion"] = np.linalg.norm(wrist, axis=2).std(axis=1)
    meta["activity_correct"] = pred.activity == pred.fused
    tables = []
    for design, keys in [("within_person", ["person"]), ("within_person_activity", ["person", "activity"])]:
        for _, block in meta.groupby(keys):
            # Identical-sized low/high groups for each stratum, leave the middle unused.
            n = len(block)//4
            if n == 0:
                continue
            ranked = block.sort_values(["motion","time"])
            for group, rows in [("quiet", ranked.head(n)), ("active", ranked.tail(n))]:
                tables.append(rows.assign(design=design, group=group))
    kept = pd.concat(tables)
    cols = ["wrist_gravity_error_pct", "ankle_gravity_error_pct", "wrist_both_units_ok", "ankle_both_units_ok",
            "sync_win", "alternative_win", "activity_correct"]
    for grouping, file in [(["design", "group"], "sensor_windows"), (["design", "person", "group"], "sensor_people")]:
        grouped = kept.groupby(grouping)
        result = grouped[cols].mean()
        result["windows"] = grouped.size()
        result["people"] = grouped.person.nunique()
        result.to_csv(HERE / (file + ".csv"))
    return pred


def stairs(pred):
    base = DISCOVERY / "stair_recovery"
    hr = pd.read_csv(base / "paired_bouts.csv").query("seconds == 10 and activity == 13").copy()
    bouts = pd.read_csv(base / "stair_bouts.csv").query("activity == 13 and duration >= 20").sort_values(["subject","start"])
    bouts["repeat"] = bouts.groupby("subject").cumcount()+1
    hr = hr.merge(bouts[["subject","repeat","start","end"]],on=["subject","repeat"], validate="one_to_one")
    assert len(hr) == 14 and hr.subject.nunique() == 7
    rows=[]
    for r in hr.itertuples():
        sub = pred[(pred.person == int(r.subject[-3:])) & (pred.activity == 13) &
                   (pred.time >= r.start-.001) & (pred.time+3.99 <= r.end+.001)]
        for part, s in [("opening", sub[sub.time+3.99 <= r.start+10]),
                        ("ending", sub[sub.time >= r.end-10]), ("whole", sub)]:
            rows.append((r.subject, r.repeat, part, len(s), int(s.ankle.eq(13).sum()), int(s.fused.eq(13).sum()),
                         r.first_hr if part=="opening" else r.last_hr if part=="ending" else r.whole_hr,
                         r.first_ankle_sd if part=="opening" else r.whole_ankle_sd if part=="whole" else np.nan))
    pd.DataFrame(rows,columns=["subject","repeat","period","windows","ankle_correct","fusion_correct","hr","ankle_magnitude_sd"]).to_csv(
        HERE/"descent_overlap.csv",index=False)


def donors():
    op = pd.read_csv(KITCHEN / "kitchen_predictions.csv.gz").query("design == 'matched_people'").copy()
    cmu = pd.read_csv(KITCHEN / "cmu_all_pairs_predictions.csv.gz")
    cmu["allocation"] = cmu.donor_one + "/" + cmu.donor_two
    methods=["real_gyromean6","tree_physical"]
    results=[]
    for corpus, data in [("OPPORTUNITY", op), ("CMU-MMAC", cmu)]:
        for fixture, d in data.groupby("fixture"):
            x = d[d.method.isin(methods)].pivot(index=["person","event_id","allocation"],columns="method",values="prediction")
            assert not x.isna().any().any()
            group = x.groupby(level=["person","event_id"])
            n, k = group.size(), group.sum()
            # Two distinct eligible training-pair allocations sampled uniformly for the same target event.
            disagreement = 2*k.mul(n,axis=0)-2*k*k
            disagreement = disagreement.div(n*(n-1),axis=0)
            cross = x[methods[0]].ne(x[methods[1]]).groupby(level=["person","event_id"]).mean()
            for name in methods:
                results.append((corpus, fixture, name, len(n), n.min(), n.max(), disagreement[name].mean(),
                                cross.mean(), int(((k[name] == 0) | (k[name] == n)).sum())))
    pd.DataFrame(results,columns=["dataset","object","method","events","min_pairs","max_pairs",
                                 "different_calibration_pair_flip","same_pair_switch_method_flip",
                                 "events_with_identical_predictions_all_pairs"]).to_csv(HERE/"donor_sensitivity.csv", index=False)


if __name__ == "__main__":
    donors()
    stairs(calibration(Path(sys.argv[1])))
