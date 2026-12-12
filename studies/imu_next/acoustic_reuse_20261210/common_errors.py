"""Use the same initially missed decisions to compare acoustic similarity and partial reuse."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def run():
    with np.load(HERE / "predictions.npz") as archive:
        models, conditions = archive["models"].tolist(), archive["conditions"].tolist()
        predictions, truth, people, records = (archive[k] for k in ("predictions", "truth", "person", "record"))
    totals, individuals = [], []
    for mi, model in enumerate(models):
        def correct(name):
            return predictions[mi, :, :, :, conditions.index(name)] == truth
        eligible = ~(correct("foreign_far").any(axis=0) | correct("shift_85").any(axis=0))
        tested = eligible.any(axis=(0, 1))
        by_person = np.unique(people[tested])
        weights = np.random.default_rng(2718).multinomial(len(by_person), np.full(len(by_person), 1 / len(by_person)), size=10000)
        gaps, counts = [], []
        for name in ("foreign_near", "shift_1"):
            hits = correct(name)
            percentages, advantages = [], []
            for who in by_person:
                mask = eligible & (people == who)
                n = mask.sum()
                numerator = hits[:, mask].sum(axis=1)
                native, common = 100 * numerator / n
                percentages.append((native, common))
                advantage = 100 * (numerator[0] - numerator[1]) / n
                advantages.append(advantage)
                individuals.append((model, name, who, n, *numerator, advantage))
            rates = np.array(percentages)
            counts.append(rates.mean(axis=0))
            gaps.append(np.asarray(advantages))
        for name, difference, arms in [
                ("foreign_near", gaps[0], counts[0]), ("shift_1", gaps[1], counts[1]),
                ("shift_1_minus_foreign_near", gaps[1] - gaps[0], counts[1] - counts[0])]:
            lo, hi = np.percentile(weights @ difference / len(by_person), [2.5, 97.5])
            totals.append((model, name, len(by_person), len(np.unique(records[tested])), tested.sum(), eligible.sum(),
                           *arms, difference.mean(), lo, hi, (difference > 0).sum(), (difference == 0).sum(),
                           (difference < 0).sum()))
    totals = pd.DataFrame(totals, columns=["model", "condition", "people", "records", "physical_windows", "opportunities",
        "native_correct_pct_or_change", "common_g_correct_pct_or_change", "gap_pp", "lo", "hi",
        "people_plus", "people_zero", "people_minus"])
    totals.to_csv(HERE / "common_errors.csv", index=False, float_format="%.8f")
    pd.DataFrame(individuals, columns=["model", "condition", "person", "opportunities", "native_correct",
        "common_g_correct", "gap_pp"]).to_csv(HERE / "common_errors_people.csv", index=False, float_format="%.8f")
    print(totals.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
