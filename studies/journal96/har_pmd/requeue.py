"""Sensitivity to a new mix of participants: reallocate the review budget in each draw."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def run(folder):
    d = pd.read_csv(folder / "ranked_submissions.csv.gz").sort_values(["method", "rank"])
    people = np.sort(d.person.unique())
    blocks = {}
    for method, frame in d.groupby("method"):
        ids = np.searchsorted(people, frame.person)
        n = np.bincount(ids, minlength=len(people))
        blocks[method] = (ids, frame.wrong.to_numpy() / n[ids])
    rng = np.random.default_rng(917)
    sums = []
    for _ in range(3000):
        weights = np.bincount(rng.integers(len(people), size=len(people)), minlength=len(people))
        rates = {}
        for method, (ids, error_contribution) in blocks.items():
            w = weights[ids]
            count = round(w.sum() * 13 / 17)
            before = np.cumsum(w) - w
            chosen = np.minimum(np.maximum(count - before, 0), w)
            assert chosen.sum() == count
            rates[method] = np.dot(chosen, error_contribution) / len(people)
        sums.append(rates)
    rates = pd.DataFrame(sums)
    output = []
    for method, base in [("paired_ratio","acc_q75"), ("paired_ratio","separate_medians"), ("separate_medians","acc_q75")]:
        delta = rates[base] - rates[method]
        output.append(dict(method=method, baseline=base, draws=len(delta), mean=delta.mean(),
                           ci95_lo=delta.quantile(.025), ci95_hi=delta.quantile(.975)))
    pd.DataFrame(output).to_csv(folder / "reallocated_person_bootstrap.csv", index=False)
    print(pd.DataFrame(output).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
