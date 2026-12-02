"""Evaluate source-blind equality grouping and count natural cross-record collisions."""
from itertools import islice
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE.parent / "classifier"
sys.path.insert(0, str(CLASSIFIER))
from classify import load_private, split_sets


def value_groups(features):
    """Exact complete-vector equality with no record metadata as input."""
    assert np.isfinite(features).all()
    table = pd.DataFrame(features, copy=False)
    return table.groupby(list(table.columns), sort=False).ngroup().to_numpy()


def pairs(sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    return int((sizes * (sizes - 1) // 2).sum())


def cross_pairs(rows, columns):
    counts = rows.groupby([*columns, "split"], sort=False).size().unstack(fill_value=0)
    return int((counts.train * counts.test).sum())


def audit_windows(cache):
    meta, inputs, _ = load_private(cache)
    assert len(meta) == 4144 and meta.record.nunique() == 1036 and meta.person.nunique() == 57
    assert meta.groupby("record").size().eq(4).all()
    splits = {name: (train, test) for name, train, test in islice(split_sets(meta), 2)}
    reference = pd.read_csv(CLASSIFIER / "predictions.csv", usecols=["split", "record", "win"])
    for name, (_, test) in splits.items():
        old = reference[reference.split.eq(name)][["record", "win"]].sort_values(["record", "win"]).to_numpy()
        current = meta.iloc[test][["record", "win"]].sort_values(["record", "win"]).to_numpy()
        np.testing.assert_array_equal(current, old)
    shuffled = np.random.default_rng(2107).permutation(len(meta))
    whole, partitioned = [], []
    for name, features in [("audio52", inputs["context_only"][:, :52]), ("whole119", inputs["native"]),
                           ("latitude1", inputs["context_only"][:, 52:])]:
        codes = np.empty(len(meta), dtype=int)
        codes[shuffled] = value_groups(features[shuffled])
        rows = pd.DataFrame({"true": meta.record, "found": codes})
        overlaps = rows.groupby(["true", "found"], sort=False).size()
        tp = pairs(overlaps)
        true_pairs = pairs(rows.true.value_counts())
        found_pairs = pairs(rows.found.value_counts())
        group_truths = rows.groupby("found").true.nunique()
        truth_groups = rows.groupby("true").found.nunique()
        exact = rows.true.map(truth_groups).eq(1) & rows.found.map(group_truths).eq(1)
        whole.append(dict(method=name, windows=len(rows), true_records=rows.true.nunique(),
                          found_groups=rows.found.nunique(), exact_records=rows.true[exact].nunique(),
                          merged_groups=int(group_truths.gt(1).sum()), split_records=int(truth_groups.gt(1).sum()),
                          true_pairs=true_pairs, candidate_pairs=found_pairs, true_positive_pairs=tp,
                          false_positive_pairs=found_pairs - tp, false_negative_pairs=true_pairs - tp))
        for split, (train, test) in splits.items():
            rows["split"] = "train"
            rows.loc[test, "split"] = "test"
            training, testing = rows.iloc[train], rows.iloc[test]
            if_shared = testing.true.isin(training.true)
            if_flagged = testing.found.isin(training.found)
            correct_link = pd.MultiIndex.from_frame(testing[["true", "found"]]).isin(
                           pd.MultiIndex.from_frame(training[["true", "found"]]))
            tp = cross_pairs(rows, ["true", "found"])
            true_cross = cross_pairs(rows, ["true"])
            found_cross = cross_pairs(rows, ["found"])
            partitioned.append(dict(method=name, split=split, train_windows=len(train), test_windows=len(test),
                    true_shared_records=testing.true[if_shared].nunique(),
                    shared_records_with_correct_link=testing.true[correct_link].nunique(),
                    true_shared_windows=int(if_shared.sum()), shared_windows_with_correct_link=int(correct_link.sum()),
                    all_flagged_test_windows=int(if_flagged.sum()),
                    flagged_without_true_shared_record=int((if_flagged & ~if_shared).sum()),
                    true_cross_pairs=true_cross, candidate_cross_pairs=found_cross, true_positive_pairs=tp,
                    false_positive_pairs=found_cross-tp, false_negative_pairs=true_cross-tp))
        if name == "audio52":
            # First-occurrence order and labels are available only after equality grouping.
            keyed = meta.assign(record=codes)
            assert keyed.groupby("record").label.nunique().eq(1).all()
            _, train_recovered, test_recovered = next(islice(split_sets(keyed), 1, 2))
            ref_train, ref_test = splits["group_recordings"]
            agreed_train = len(np.intersect1d(train_recovered, ref_train))
            agreed_test = len(np.intersect1d(test_recovered, ref_test))
            split_summary = dict(agreed_train=agreed_train, agreed_test=agreed_test,
                                 reference_train=len(ref_train), reference_test=len(ref_test),
                                 recovered_train=len(train_recovered), recovered_test=len(test_recovered),
                                 disagreements=len(meta) - agreed_train - agreed_test)
    pd.DataFrame(whole).to_csv(HERE / "window_groups.csv", index=False)
    pd.DataFrame(partitioned).to_csv(HERE / "cross_partition.csv", index=False)
    pd.DataFrame([split_summary]).to_csv(HERE / "recovered_split.csv", index=False)
    print(pd.DataFrame(whole).to_string(index=False), pd.DataFrame(partitioned).to_string(index=False),
          split_summary, sep="\n", flush=True)


def audit_release(cache):
    columns = [f"audio_naive:mfcc{i}:{stat}" for stat in ("mean", "std") for i in range(13)]
    values, subjects, label_known, label_positive = [], [], [], []
    with ZipFile(cache / "features.zip") as release:
        names = sorted(n for n in release.namelist() if n.endswith(".csv.gz"))
        assert len(names) == len({Path(name).name.split('.')[0] for name in names}) == 60
        for person, member in enumerate(names):
            fields = {"timestamp", *columns}
            part = pd.read_csv(release.open(member), compression="gzip",
                               usecols=lambda name: name in fields or name.startswith("label:"),
                               float_precision="round_trip")
            assert part.timestamp.notna().all() and not part.timestamp.duplicated().any()
            flags = part.filter(regex=r"^label:")
            assert flags.shape[1] == 51
            label_known.append(flags.notna().any(axis=1).to_numpy())
            label_positive.append(flags.eq(1).any(axis=1).to_numpy())
            values.append(part[columns].to_numpy())
            subjects.append(np.full(len(part), person, dtype=int))
    x = np.vstack(values)
    people = np.concatenate(subjects)
    finite = np.isfinite(x)
    complete = finite.all(axis=1)
    absent = ~finite.any(axis=1)
    known, positive = np.concatenate(label_known), np.concatenate(label_positive)
    scope = [(name, int(mask.sum()), int((mask & complete).sum())) for name, mask in
             [("all_rows", np.ones(len(x), bool)), ("any_known_clean_label", known),
              ("any_positive_clean_label", positive), ("all_51_clean_labels_missing", ~known)]]
    pd.DataFrame(scope, columns=["population", "person_timestamp_rows", "complete_audio_rows"]).to_csv(
        HERE / "record_scope.csv", index=False)
    coverage = dict(recordings=len(x), people=len(names), complete=int(complete.sum()), all_missing=int(absent.sum()),
                    partial=int((~complete & ~absent).sum()))
    pd.DataFrame([coverage]).to_csv(HERE / "release_coverage.csv", index=False)
    zero_sd = (x[:, 13:] == 0).all(axis=1)
    result = []
    for name, take in [("all_complete", complete), ("all_std_zero", complete & zero_sd),
                       ("some_std_nonzero", complete & ~zero_sd)]:
        rows = pd.DataFrame({"group": value_groups(x[take]) if take.any() else [],
                             "person": people[take]})
        counts = rows.groupby("group").size()
        multiple = counts[counts > 1]
        total_pairs = pairs(multiple)
        within_person = pairs(rows.groupby(["group", "person"]).size())
        result.append(dict(subset=name, records=len(rows), unique_groups=len(counts), collision_groups=len(multiple),
                           records_in_collisions=int(multiple.sum()), max_group=int(counts.max()) if len(counts) else 0,
                           false_pairs_total=total_pairs, false_pairs_same_person=within_person,
                           false_pairs_different_people=total_pairs - within_person))
    pd.DataFrame(result).to_csv(HERE / "release_collisions.csv", index=False)
    print(coverage, pd.DataFrame(result).to_string(index=False), sep="\n", flush=True)


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    audit_windows(cache)
    audit_release(cache)
