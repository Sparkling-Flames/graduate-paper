"""Can anonymous table columns identify a repeated grouping without record or feature names?"""
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hidden_record_audit_20261202"))
from audit import cross_pairs, pairs, value_groups
from classify import load_private, split_sets


def blind_groups(matrix):
    votes, seen_columns = defaultdict(list), set()
    for j, values in enumerate(matrix.T):
        if not np.isfinite(values).all():
            continue
        codes, _ = pd.factorize(values, sort=False)
        counts = np.bincount(codes)
        if counts.min() < 2 or len(counts) <= counts.max():
            continue
        # Normalize signed zero for numeric equality of otherwise identical columns.
        signature = np.where(values == 0, 0., values).tobytes()
        if signature in seen_columns:
            continue
        seen_columns.add(signature)
        votes[codes.astype(np.int32).tobytes()].append(j)

    ranking = sorted(votes.items(), key=lambda entry: len(entry[1]), reverse=True)
    leader = len(ranking[0][1]) if ranking else 0
    audit = dict(eligible_columns=len(seen_columns), candidate_partitions=len(votes), leader_votes=leader,
                 runner_up_votes=len(ranking[1][1]) if len(ranking) > 1 else 0)
    if leader < 2 or 2 * leader <= len(seen_columns):
        return None, [], audit
    key, voters = ranking[0]
    return np.frombuffer(key, dtype=np.int32), voters, audit


def hide_order(matrix, seed):
    rng = np.random.default_rng(seed)
    rows = rng.permutation(matrix.shape[0])
    cols = rng.permutation(matrix.shape[1])
    blind, voters, report = blind_groups(matrix[rows][:, cols])
    if blind is None:
        return None, [], report
    restored = np.empty(len(rows), dtype=int)
    restored[rows] = blind
    return restored, cols[voters], report


def score(key, truth, split):
    ref_pairs = pairs(pd.Series(truth).value_counts())
    result = dict(true_groups=len(np.unique(truth)), true_singletons=int(pd.Series(truth).value_counts().eq(1).sum()),
                  true_pairs=ref_pairs, found_groups=0, exact_groups=0,
                  tp_pairs=0, fp_pairs=0, missed_or_unresolved_pairs=ref_pairs, assigned_rows=0)
    if key is None:
        return result
    rows = pd.DataFrame({"true": truth, "found": key})
    tp = pairs(rows.groupby(["true", "found"], sort=False).size())
    fp = pairs(rows.found.value_counts()) - tp
    split_true = rows.groupby("true").found.nunique()
    merged = rows.groupby("found").true.nunique()
    exact = rows.found.map(merged).eq(1) & rows.true.map(split_true).eq(1)
    result.update(found_groups=rows.found.nunique(), exact_groups=rows.loc[exact, "true"].nunique(),
                  tp_pairs=tp, fp_pairs=fp, missed_or_unresolved_pairs=ref_pairs - tp, assigned_rows=len(key))
    if split is not None:
        rows["split"] = split
        hit = cross_pairs(rows, ["true", "found"])
        result.update(cross_tp_pairs=hit, cross_fp_pairs=cross_pairs(rows, ["found"]) - hit,
                      cross_missed_pairs=cross_pairs(rows, ["true"]) - hit)
    return result


def uci_rows(archive):
    with ZipFile(archive) as outer:
        with ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
            def load(pattern):
                return np.concatenate([np.loadtxt(inner.open(f"UCI HAR Dataset/{part}/{pattern}_{part}.txt"))
                                       for part in ("train", "test")])
            return load("X"), load("subject"), load("y")


def run(cache, uci):
    meta, inputs, _ = load_private(cache)
    truth = meta.record.to_numpy()
    native, acc = inputs["native"], inputs["native_acc_only"]
    audio = inputs["context_only"][:, :52]
    assert native.shape == (4144, 119) and acc.shape == (4144, 66)
    roles = ["acc"] * 66 + ["audio_" + stat for stat in ("mean", "std", "min", "max") for _ in range(13)] + ["latitude"]
    _, _, test = next(split_sets(meta))
    split = np.full(len(meta), "train", dtype=object)
    split[test] = "test"
    cases, roles_table = [], []

    def evaluate(name, matrix, families, expected_truth=None, row_split=None, people=None, labels=None):
        group, voters, audit = hide_order(matrix, 311)
        other, _, audit2 = hide_order(matrix, 781)
        assert audit == audit2
        if group is not None:
            assert other is not None
            np.testing.assert_array_equal(pd.factorize(group)[0], pd.factorize(other)[0])
        else:
            assert other is None
        counts = Counter(families[j] for j in voters)
        roles_table.extend((name, family, n) for family, n in sorted(counts.items()))
        row = dict(case=name, rows=len(matrix), columns=matrix.shape[1], decision="group" if group is not None
                   else "abstain", **audit)
        if expected_truth is not None:
            row.update(score(group, expected_truth, row_split))
        if people is not None and group is not None:
            u = pd.DataFrame({"group": group, "person": people, "label": labels})
            total = pairs(u.groupby("group").size())
            row["uci_cross_person_pairs"] = total - pairs(u.groupby(["group", "person"]).size())
            row["uci_cross_activity_pairs"] = total - pairs(u.groupby(["group", "label"]).size())
        cases.append(row)

    evaluate("full_anonymous", native, roles, truth, split)
    known = score(value_groups(audio), truth, split)
    cases.append(dict(case="known_audio52", rows=len(audio), columns=52, decision="group", **known))

    rng = np.random.default_rng(309)
    order = meta.assign(rand=rng.random(len(meta))).groupby("record").rand.rank(method="first").to_numpy()
    choice = rng.random(truth.max() + 1)
    for lower in (2, 1):
        keep = order <= (lower + np.floor(choice[truth] * (5 - lower)))
        evaluate(f"variable_{lower}_to_4", native[keep], roles, truth[keep])
    evaluate("acc_only", acc, ["acc"] * 66, truth)
    platform = meta.platform.eq("android").to_numpy()
    slot = meta.win.to_numpy()
    low_card = np.column_stack([acc, platform, 3 + 2 * platform, slot, (slot + 1) ** 2])
    evaluate("controlled_low_cardinality", low_card, ["acc"] * 66 + ["coarse_metadata"] * 4, truth)

    sample = pd.read_csv(cache / "attoumi_sample.csv")
    days = sample.timestamp.iloc[truth].to_numpy() // 86400
    metadata = pd.DataFrame({"person": meta.person, "utc_day": days, "x": acc[:, 0], "y": acc[:, 1]})
    by_day = metadata.groupby(["person", "utc_day"])[["x", "y"]].transform("mean").to_numpy()
    evaluate("controlled_day_summaries", np.column_stack([acc, by_day]), ["acc"] * 66 + ["day"] * 2, truth)
    day_all = pd.DataFrame(acc).groupby([metadata.person, metadata.utc_day]).transform("mean").to_numpy()
    for name, original, fields in [("acc", acc, ["acc"] * 66), ("full", native, roles)]:
        evaluate("posthoc_day66_with_" + name, np.column_stack([original, day_all]), fields + ["day"] * 66, truth)
    matrix, users, activities = uci_rows(uci)
    assert matrix.shape == (10299, 561)
    evaluate("uci_official", matrix, ["window_features"] * 561, people=users, labels=activities)
    table = pd.DataFrame(cases)
    table.to_csv(HERE / "audit_results.csv", index=False)
    pd.DataFrame(roles_table, columns=["case", "family_after_unblinding", "votes"]).to_csv(
        HERE / "winning_features.csv", index=False)
    print(table.to_string(index=False))
    print(roles_table)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
