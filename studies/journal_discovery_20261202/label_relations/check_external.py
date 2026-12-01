"""Summarize public annotation names, without retaining sensor streams or identifiers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
from pathlib import Path
from urllib.request import urlopen


def read_labels(person):
    url = f"https://dahcc.idlab.ugent.be/data/Protego_anom/_participant{person}/labels.csv"
    with urlopen(url, timeout=45) as response:
        table = csv.DictReader(StringIO(response.read().decode("utf-8-sig")))
        fields = tuple(table.fieldnames)
        rows = list(table)
    labels = Counter(label.strip() for row in rows for label in row["ontology_label"].split(",") if label.strip())
    return fields, len(rows), labels


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_labels, range(1, 32)))
    print("schemas", Counter(fields for fields, _, _ in results))
    print("files", len(results), "rows", sum(n for _, n, _ in results))
    totals, participants = Counter(), Counter()
    for _, _, labels in results:
        totals.update(labels)
        participants.update(labels.keys())
    with Path(__file__).with_name("external_dahcc_labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["reported_label", "intervals", "participants"])
        writer.writerows((label, totals[label], participants[label]) for label in sorted(totals))
