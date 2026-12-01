"""Count real inverse labels in the CMU-MMAC Brownie annotations before scoring sensor data."""
from collections import Counter
import csv
from pathlib import Path
import sys
from zipfile import ZipFile


def summarize(directory):
    counts = Counter()
    participants = set()
    for path in sorted(directory.glob("S*_Brownie.zip")):
        person = path.stem.split("_")[0]
        participants.add(person)
        with ZipFile(path) as archive:
            labels, = [n for n in archive.namelist() if Path(n).name == "labels.dat"]
            for line in archive.read(labels).decode().splitlines():
                fields = line.split()
                if len(fields) != 3:
                    continue
                verb, obj, *_ = fields[2].split("-")
                if verb in ("open", "close", "twist_on", "twist_off"):
                    counts[person, obj, verb] += 1
    target = Path(__file__).with_name("cmu_support.csv")
    with target.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["object", "first", "second", "first_events", "second_events", "people_with_both", "people_in_release"])
        for obj in sorted({k[1] for k in counts}):
            first, second = ("twist_off", "twist_on") if obj == "cap" else ("open", "close")
            a = [counts[p, obj, first] for p in sorted(participants)]
            b = [counts[p, obj, second] for p in sorted(participants)]
            writer.writerow([obj, first, second, sum(a), sum(b), sum(x > 0 and y > 0 for x, y in zip(a, b)), len(participants)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
