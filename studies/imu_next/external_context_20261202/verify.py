"""Rebuild F1, uncertainty and class effects independently from discrete saved predictions."""
from pathlib import Path
import itertools

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NCLASS = 6


def check(prefix):
    archive = np.load(HERE / (prefix + "predictions.npz"))
    truth = archive["truth"]
    people, idx = np.unique(archive["person"], return_inverse=True)
    assert len(people) == 24 and len(truth) == (536 if "alias_refit_" in prefix else 540)
    assert len(np.unique(np.column_stack((archive["record"], archive["window"])), axis=0)) == len(truth)
    draws = np.random.default_rng(2718).multinomial(len(people), np.full(len(people), 1/len(people)), size=2000)
    weights = np.vstack((np.ones(len(people), dtype=int), draws))
    original = pd.read_csv(HERE / (prefix + "scores.csv")).set_index(
        ["seed", "si_person_parity", "unit", "context", "same_acc", "same_context"])
    means, class_scores = {}, []
    for key in archive.files:
        if key in ("person", "truth", "record", "window"):
            continue
        mirror, rest = key.split("_", 1)
        unit, context, accel, ctx = rest.rsplit("_", 3)
        total = np.zeros(len(weights))
        for seed, pred in enumerate(archive[key], 1):
            cells = (idx * NCLASS + truth) * NCLASS + pred
            cm = np.bincount(cells, minlength=len(people)*NCLASS*NCLASS).reshape(len(people), NCLASS, NCLASS)
            denom = weights @ (cm.sum(axis=1) + cm.sum(axis=2))
            twice_tp = 2 * (weights @ np.diagonal(cm, axis1=1, axis2=2))
            f = np.divide(twice_tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
            each = f.mean(axis=1)
            expected = original.loc[(seed, int(mirror), unit, context, accel == "True", ctx == "True"), "macro_f1"]
            np.testing.assert_allclose(each[0], expected, atol=6e-10, rtol=0)
            if unit != "context_only":
                class_scores.extend((seed, int(mirror), unit, context, accel, ctx, label, val)
                                    for label, val in enumerate(f[0]))
            total += each / 20
        means[(int(mirror), unit, context, accel, ctx)] = total
    counts = pd.Series(truth).value_counts()
    classes = pd.DataFrame(class_scores, columns=["seed", "mirror", "unit", "context", "same_acc",
                                                "same_context", "label", "f1"])
    classes = classes.groupby(["context", "same_acc", "same_context", "label", "unit"]).f1.mean().unstack()
    classes["gain_pp"] = 100 * (classes.common_g - classes.mixed)
    classes["test_windows"] = classes.index.get_level_values("label").map(counts)
    classes.to_csv(HERE / (prefix + "by_activity.csv"), float_format="%.7f")
    rows = []
    def append(kind, a, c, what, curve):
        rows.append((kind, a, c, what, curve[0], *np.percentile(curve[1:], [2.5, 97.5])))
    for kind in ("prefix", "local"):
        for a, c in itertools.product(("False", "True"), repeat=2):
            key = (0, "common_g", kind, a, c)
            if key not in means:
                continue
            curves = [100*(means[m,"common_g",kind,a,c]-means[m,"mixed",kind,a,c]) for m in (0,1)]
            append(kind, a, c, "gain_common_g_minus_mixed", np.mean(curves, axis=0))
    prior = pd.read_csv(HERE / (prefix + "intervals.csv"))
    for a in ("False", "True"):
        curves = []
        for m in (0,1):
            same = means[m,"common_g","prefix",a,"True"] - means[m,"mixed","prefix",a,"True"]
            other = means[m,"common_g","prefix",a,"False"] - means[m,"mixed","prefix",a,"False"]
            curves.append(100*(same-other))
        curve = np.mean(curves, axis=0)
        append("prefix", a, "vary", "delta_gain_same_minus_other_context", curve)
        bounds = prior.loc[(prior.same_acc == (a == "True")) & prior.allocation.eq("mean_mirrors"), ["low_pp","high_pp"]]
        np.testing.assert_allclose(np.percentile(curve[1:], [2.5,97.5]), bounds.iloc[0], atol=6e-6, rtol=0)
    pd.DataFrame(rows, columns=["context","same_acc","same_context","comparison","mean_pp","low_pp","high_pp"]).to_csv(
        HERE / (prefix + "verified_effects.csv"), index=False, float_format="%.5f")
    print(prefix or "real_release", "verified", len(original), "scores")


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["", "scale_only_", "alias_refit_"]:
        check(name)
