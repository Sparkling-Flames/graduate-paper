"""Apply the published trial splits to raw file sizes and a confirmed duplicate pair."""
import csv
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE_NAME = re.compile(r"A_DeviceMotion_data/([a-z]+)_([0-9]+)/sub_([0-9]+)\.csv")
ALL_ACTIVITIES = {"dws", "ups", "wlk", "jog", "sit", "std"}


def load_records(archive):
    rows = []
    with ZipFile(archive) as z:
        for filename in z.namelist():
            match = ARCHIVE_NAME.fullmatch(filename)
            if match:
                activity, trial, person = match.groups()
                with z.open(filename) as f:
                    samples = sum(1 for _ in f) - 1
                rows.append((filename.split("/", 1)[1], activity, int(trial), int(person), samples))
    assert len(rows) == 360 and len({row[3] for row in rows}) == 24
    return rows


def run(archive):
    with (HERE.parent / "external_context_20261202" / "matching_public_raw_files.csv").open(encoding="utf-8") as f:
        pair, = csv.DictReader(f)
    duplicate = {pair["first"], pair["second"]}
    repeated_rows = int(pair["equal_leading_rows"])
    assert len(duplicate) == 2 and pair["same_bytes"] == "True" and pair["channels"] == "12"
    records = load_records(archive)
    output = []
    configs = (
        ("six_activity_import_and_sensplit", ALL_ACTIVITIES, 1081446, 331419),
        ("pmc_combined_original", ALL_ACTIVITIES - {"sit"}, 846789, 227298),
        ("four_activity_trial_classifier", ALL_ACTIVITIES - {"sit", "std"}, 621973, 145687),
    )
    for name, activities, expected_train, expected_test in configs:
        for side, expected in (("train", expected_train), ("test", expected_test)):
            subset = [r for r in records if r[1] in activities and (r[2] > 10) == (side == "test")]
            size = sum(r[-1] for r in subset)
            assert size == expected
            affected = [r for r in subset if r[0] in duplicate]
            sit = [r for r in subset if r[1] == "sit"]
            assert all(r[-1] == repeated_rows for r in affected)
            repeated = sum(r[-1] for r in affected)
            sitting_rows = sum(r[-1] for r in sit)
            output.append((name, side, len(subset), size, len(sit), sitting_rows, len(affected),
                           repeated, 100 * repeated / size, 100 * repeated / sitting_rows if sit else None))
    with (HERE / "official_splits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("source", "side", "recordings", "raw_rows", "sitting_recordings", "sitting_rows",
                         "known_pair_recordings", "known_pair_rows", "percent_all_rows", "percent_sitting_rows"))
        writer.writerows(output)
    for row in output:
        print(row)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
