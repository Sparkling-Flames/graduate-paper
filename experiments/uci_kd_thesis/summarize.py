"""Recompute the main and paired results from saved official-test predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def score(y, pred):
    f1 = []
    for label in range(6):
        truth, guessed = y == label, pred == label
        denominator = truth.sum() + guessed.sum()
        f1.append(2 * (truth & guessed).sum() / denominator if denominator else 0.0)
    return np.mean(f1)


def summarize(folder):
    frozen = json.loads((folder / "freeze.json").read_text())
    receipt = json.loads((folder / "first_test.json").read_text())
    assert frozen["frozen_utc"] <= receipt["opened_utc"]
    raw = np.load(folder / "predictions.npz")
    truth, subjects = raw["label"], raw["subject"]
    assert len(truth) == receipt["windows"] and sorted(set(subjects)) == receipt["people"]
    overall = rows(folder / "overall.csv")
    per_subject = rows(folder / "by_person.csv")
    assert len(overall) == len(frozen["models"]) == 10 and len(per_subject) == 90
    methods = {}
    for record in overall:
        run = record["run"]
        pred = raw[run]
        f1 = score(truth, pred)
        np.testing.assert_allclose(f1, float(record["macro_f1"]), atol=1e-12)
        np.testing.assert_allclose((truth == pred).mean(), float(record["accuracy"]), atol=1e-12)
        for person in [p for p in per_subject if p["run"] == run]:
            mask = subjects == int(person["person"])
            assert mask.sum() == int(person["windows"])
            np.testing.assert_allclose(score(truth[mask], pred[mask]), float(person["macro_f1"]), atol=1e-12)
        method = "teacher" if record["width"] == "32" else record["method"]
        methods.setdefault(method, {})[record["seed"]] = f1
    paired = []
    for seed, kd in methods["kd_ce"].items():
        for baseline in ["ce", "ls"]:
            paired.append(dict(seed=seed, comparison="KD - " + baseline.upper(),
                               delta_f1_pp=100 * (kd - methods[baseline][seed])))
    with (folder / "paired.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    for method, scores in methods.items():
        print(method, "macro-F1 %", round(100 * np.mean(list(scores.values())), 4))
    print("Validated 10 overall and 90 participant-level scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    summarize(parser.parse_args().out)
