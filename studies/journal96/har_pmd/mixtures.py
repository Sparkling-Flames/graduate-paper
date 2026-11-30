"""Use exactly one blinded encoding per recording and vary the assumed incoming mix."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def run(folder):
    scores = pd.read_csv(folder / "decisions.csv").query("policy == 'forced'")
    ids = np.sort(scores.record.unique())
    n = len(ids)
    budget = round(13 * n / 17)
    groups = {}
    for method, data in scores.groupby("method"):
        groups[method] = {}
        for field in ["agree_subgroups", "distance", "wrong"]:
            groups[method][field] = data.pivot(index="record", columns="encoding", values=field).loc[ids, ["SI", "g"]].to_numpy()

    rng = np.random.default_rng(917)
    rows = []
    records = np.arange(n)
    for fraction in [.01, .1, .5]:
        ng = round(fraction * n)
        for trial in range(100):
            encoding = np.zeros(n, dtype=int)
            encoding[rng.choice(n, ng, replace=False)] = 1
            tie = rng.permutation(n)
            for method in [*groups, "always_keep"]:
                if method == "always_keep":
                    wrong = encoding.astype(bool)
                    auto = np.argsort(tie)[:budget]
                else:
                    cols = groups[method]
                    agree = cols["agree_subgroups"][records, encoding]
                    distance = cols["distance"][records, encoding]
                    wrong = cols["wrong"][records, encoding]
                    auto = np.lexsort((tie, distance, -agree))[:budget]
                g = encoding[auto] == 1
                si_wrong = (wrong[auto] & ~g).sum()
                g_wrong = (wrong[auto] & g).sum()
                rows.append(dict(g_fraction=fraction, trial=trial, method=method, records=n,
                                 g_present=ng, review=n-budget, si_auto=budget-g.sum(), g_auto=g.sum(),
                                 si_wrong=si_wrong, g_wrong=g_wrong, total_wrong=si_wrong+g_wrong,
                                 auto_right=budget-si_wrong-g_wrong))
    results = pd.DataFrame(rows)
    assert (results.auto_right + results.total_wrong + results.review == n).all()
    results.to_csv(folder / "mixture_trials.csv", index=False)
    stats = results.groupby(["g_fraction", "method"])[["si_wrong", "g_wrong", "total_wrong", "auto_right", "review"]].median()
    stats.to_csv(folder / "mixture_medians.csv")
    print(stats.to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
