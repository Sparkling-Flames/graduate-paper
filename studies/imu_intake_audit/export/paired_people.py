"""Aggregate paired native SI errors by anonymous source participant at a fixed release."""
import argparse
from pathlib import Path, PurePosixPath

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path, help="One repository-relative blob path per line at commit 348768b")
    args = parser.parse_args()
    files = [PurePosixPath(line) for line in args.tree.read_text(encoding="utf-8-sig").splitlines()
                   if PurePosixPath(line).match("trial_*.csv")]
    # audit.py ordered archive member names as strings, including their shared archive prefix.
    files = sorted(files, key=lambda path: path.as_posix())
    source = pd.read_csv(HERE/"native_inventory.csv").query("corpus == 'ThreePositions'").sort_values("file").copy()
    assert len(files) == len(source) == 646
    assert source.file.tolist() == list(range(1, 647))
    assert [path.parent.name for path in files] == source.activity.tolist()
    source["person"] = [path.parts[-4] for path in files]
    assert source.person.nunique() == 36
    output = pd.read_csv(HERE/"native_predictions.csv").query("corpus == 'ThreePositions' and seconds == 12")
    output = output.pivot(index="file", columns="method", values="unit")[["acc_tree", "dual_tree"]]
    source = source.merge(output, on="file", validate="one_to_one").query("evidence == 'SI'").copy()
    source["old_error"] = source.acc_tree.eq("g")
    source["new_error"] = source.dual_tree.eq("g")
    source["fixed"] = source.old_error & ~source.new_error
    source["harmed"] = ~source.old_error & source.new_error
    source["both_error"] = source.old_error & source.new_error
    totals = []
    for name, frame in [("acceleration", source), ("acceleration_and_gyro", source[source.gyro_evidence.eq("rad/s")])]:
        per_person = frame.groupby("person")[["fixed", "harmed"]].sum()
        delta = per_person.fixed - per_person.harmed
        totals.append(dict(scope=name, files=len(frame), people=len(per_person),
                           acc_tree_errors=frame.old_error.sum(), dual_tree_errors=frame.new_error.sum(),
                           fixed=frame.fixed.sum(), harmed=frame.harmed.sum(), both_wrong=frame.both_error.sum(),
                           both_right=sum(~(frame.old_error | frame.new_error)),
                           people_with_fixes=sum(per_person.fixed > 0), max_fixed_in_one_person=per_person.fixed.max(),
                           people_with_harm=sum(per_person.harmed > 0), max_harmed_in_one_person=per_person.harmed.max(),
                           people_better=sum(delta > 0), people_tied=sum(delta == 0), people_worse=sum(delta < 0)))
    table = pd.DataFrame(totals)
    assert (table.acc_tree_errors - table.dual_tree_errors == table.fixed - table.harmed).all()
    assert (table.files == table.fixed + table.harmed + table.both_wrong + table.both_right).all()
    table.to_csv(HERE/"paired_people.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
