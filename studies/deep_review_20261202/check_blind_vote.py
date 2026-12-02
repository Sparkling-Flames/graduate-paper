"""Constructed falsification of the archived blind-column voting rule.

This is a representation-invariance stress test, NOT a natural-data replication
or a new blind external validation.  It executes the original blind_groups
function extracted with AST, without importing its raw-data dependencies.
Run from any directory: python studies/deep_review_20261202/check_blind_vote.py
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "imu_next/blind_columns_20261202/run.py"


def load_original():
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "blind_groups")
    extracted = ast.Module(body=[function], type_ignores=[])
    scope = {"np": np, "pd": pd, "defaultdict": defaultdict}
    exec(compile(extracted, str(SOURCE), "exec"), scope)
    return scope["blind_groups"], hashlib.sha256(source.encode()).hexdigest()


def same_partition(a, b):
    return bool(np.array_equal(a[:, None] == a[None, :],
                               b[:, None] == b[None, :]))


def score(groups, truth):
    if groups is None:
        return {"decision": "abstain", "assigned_rows": 0,
                "true_pair_hits": 0, "false_pair_links": 0}
    upper = np.triu(np.ones((len(truth), len(truth)), dtype=bool), 1)
    reference = truth[:, None] == truth[None, :]
    predicted = groups[:, None] == groups[None, :]
    return {"decision": "group", "assigned_rows": len(truth),
            "true_pair_hits": int((upper & reference & predicted).sum()),
            "false_pair_links": int((upper & ~reference & predicted).sum())}


def run():
    blind_groups, digest = load_original()
    # Nested, anonymous repeated numerical features: 16 records, 8 days.
    # Values intentionally encode perfectly separated repeated summaries.  Their
    # physical names are used only for scoring, never passed to the function.
    record = np.repeat(np.arange(16), 3)
    day = record // 2
    r, d = record.astype(float), day.astype(float)
    base = np.column_stack([r, 3*r + 1, d])
    exact_copies = np.column_stack([base, d, d, d])
    recodings = np.column_stack([base, 2*d + 100, 3*d + 200, 5*d + 300])
    singleton = np.vstack([base, [1e6, 2e6, 3e6]])
    cases = [
        ("base_2_record_1_day", base, record, day),
        ("same_information_exact_day_duplicates", exact_copies, record, day),
        ("same_information_invertible_day_recodings", recodings, record, day),
        ("base_plus_one_unrelated_singleton", singleton,
         np.r_[record, 16], np.r_[day, 8]),
    ]
    rows = []
    for name, matrix, truth, day_truth in cases:
        found, voters, audit = blind_groups(matrix)
        recovered = ("none" if found is None else
                     "record" if same_partition(found, truth) else
                     "day" if same_partition(found, day_truth) else "other")
        rows.append({"case": name, "rows": len(matrix),
                     "columns": matrix.shape[1], "recovered_partition": recovered,
                     "voter_column_indices": voters, **audit, **score(found, truth)})
    expected = ["record", "record", "day", "none"]
    assert [x["recovered_partition"] for x in rows] == expected
    # All recoded day features are bijections of the existing day column; they
    # add no information about row grouping. Exact duplicates are deduplicated.
    for j in range(3, recodings.shape[1]):
        assert same_partition(recodings[:, 2], recodings[:, j])
    output = {
        "evidence_type": "constructed_stress_test_not_external_replication",
        "audited_commit": "5fb32c4f0a755146ff0dedc12738dcefa375ed22",
        "original_source": str(SOURCE.relative_to(HERE.parent.parent)),
        "original_source_sha256": digest,
        "claims": [
            "Invertible recodings add no grouping information but can change the selected partition.",
            "Raw-value duplicate removal does not ensure invariance to redundant feature engineering.",
            "One unrelated singleton can make this rule abstain on all previously resolved rows.",
            "A table partition alone does not establish its physical recording or day semantics.",
        ],
        "limitations": [
            "Constructed, finite example; does not estimate prevalence or accuracy on natural datasets.",
            "Abstention is not a false assignment, but its coverage is globally unstable here.",
            "Recovering multiple candidate partitions does not by itself identify physical provenance.",
        ],
        "cases": rows,
    }
    (HERE / "blind_vote_stress.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(HERE / "blind_vote_stress.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["voter_column_indices"]).to_string(index=False))


if __name__ == "__main__":
    run()
