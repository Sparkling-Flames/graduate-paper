"""Audit segment budgets and score paired predictions before plotting."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import CODES, DEV, GROUPS, HERE, SEEDS, TRAIN


def score(out):
    rows, budget = [], []
    for block, ids in GROUPS.items():
        exposure = {2: [], 4: []}
        reference = None
        for name in ("2a", "2b", "4a", "4b"):
            folder = out / block / name
            seg = pd.read_csv(folder / "segments.csv")
            count = int(name[0])
            assert set(seg.person) <= set(ids) and seg.person.nunique() == count
            lengths = seg.stop - seg.start
            assert len(seg) == 24 and (lengths == 768).all() and (seg.stop <= seg.samples).all()
            assert (seg.groupby("label").size() == 4).all()
            assert len(seg.groupby(["label", "rep"])) == 12 and (seg.groupby(["label", "rep"]).size() == 2).all()
            exposure[count].extend(seg[["entry", "start", "stop"]].itertuples(index=False, name=None))
            budget.append(dict(block=block, arm=name, people=" ".join(map(str, sorted(set(seg.person)))),
                clips=len(seg), seconds=lengths.sum()/50, windows=((lengths - 128)//64 + 1).sum()))
            with np.load(folder / "predictions.npz") as z:
                people, y = z["people"], z["labels"]
                if reference is None:
                    reference = (people.copy(), y.copy())
                np.testing.assert_array_equal(people, reference[0])
                np.testing.assert_array_equal(y, reference[1])
                assert set(people) == DEV | (TRAIN - set(ids))
                keys = {"teacher"} | {f"{m}_{s}" for m in ("ls", "kd_ce") for s in SEEDS}
                assert set(z.files) == keys | {"labels", "people"}
                for key in sorted(keys):
                    pred = z[key]
                    method, seed = ("teacher", 20261120) if key == "teacher" else key.rsplit("_", 1)
                    for person in sorted(set(people)):
                        mask = people == person
                        truth, guess = y[mask], pred[mask]
                        assert set(truth) == set(range(6)) and np.isin(guess, range(6)).all()
                        f1 = f1_score(truth, guess, labels=range(6), average=None)
                        cm = confusion_matrix(truth, guess, labels=range(6))
                        np.testing.assert_allclose(f1, 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
                        rows.append(dict(block=block, variant=name[1], coverage=count, method=method,
                            seed=int(seed), person=person, cohort="primary" if person in DEV else "rotation",
                            windows=len(truth), macro_f1=100*f1.mean(), **dict(zip(CODES, 100*f1))))
        assert len(set(exposure[2])) == 48 and sorted(exposure[2]) == sorted(exposure[4])
    pd.DataFrame(budget).to_csv(out / "budgets.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    stats = df.groupby(["cohort", "coverage", "method"]).macro_f1.mean().unstack()
    stats["kd_minus_ls"] = stats.kd_ce - stats.ls
    stats.to_csv(out / "means.csv")
    by = ["cohort", "block", "person", "seed"]
    students = df[df.method != "teacher"]
    paired = students.groupby(by + ["method", "coverage"]).macro_f1.mean().unstack(["method", "coverage"])
    delta = pd.DataFrame(index=paired.index)
    for m in ("ls", "kd_ce"):
        delta[m + "_four_minus_two"] = paired[m, 4] - paired[m, 2]
    for n in (2, 4):
        delta[f"kd_minus_ls_{n}"] = paired["kd_ce", n] - paired["ls", n]
    delta["interaction"] = delta.kd_minus_ls_4 - delta.kd_minus_ls_2
    np.testing.assert_allclose(delta.interaction, delta.kd_ce_four_minus_two - delta.ls_four_minus_two)
    assert not delta.isna().any().any() and len(delta) == 4 * 16 * 3
    delta.to_csv(out / "paired.csv")
    primary = delta.loc["primary"]
    for axis in ("block", "person", "seed"):
        print(axis, primary.groupby(axis).interaction.mean().round(3).to_dict())
    print(stats.round(3))
    print("Interactions", delta.groupby("cohort").interaction.mean().round(3).to_dict())
    return stats, primary


def plot(out, stats, primary):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for key, label, color in [("ls", "Label smoothing", "#28788b"), ("kd_ce", "Distillation", "#b35e31")]:
        line = stats.loc["primary", key]
        ax.plot(line.index, line.values, "o-", color=color, label=label, linewidth=2)
    ax.set(xticks=[2, 4], xlim=(1.7, 4.3), xlabel="People supplying labeled clips", ylabel="Six-class macro-F1 (%)",
           title="Same 6.144 min of labeled signal")
    ax.legend(frameon=False)
    blocks = primary.groupby("block").interaction.mean()
    persons = primary.groupby("person").interaction.mean()
    bx.axvline(0, color="0.5", linewidth=1)
    bx.scatter(blocks, list(range(4)), color="#385675", label="Training quartet")
    bx.scatter(persons, list(range(4, 8)), color="#8b7245", marker="s", label="Evaluation person")
    bx.set(yticks=range(8), yticklabels=[f"Group {b}" for b in blocks.index] +
           [f"Person {p}" for p in persons.index], xlabel="Change in KD minus LS (percentage points)",
           title="How the relative KD result changes")
    bx.invert_yaxis()
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "coverage.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    stats, primary = score(out)
    plot(out, stats, primary)
