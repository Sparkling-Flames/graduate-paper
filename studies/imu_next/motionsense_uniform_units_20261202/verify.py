"""Recompute every recorded cell and participant-paired contrasts from discrete labels."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    z = np.load(HERE / "predictions.npz")
    table = pd.read_csv(HERE / "scores.csv")
    y = z["truth"]
    people, which = np.unique(z["person"], return_inverse=True)
    assert len(people)==24 and len(y)==331419
    groups = {"all":np.ones(len(y),bool),"known_copy":z["copy"],"other":~z["copy"]}
    for row in table.itertuples():
        mask = groups[row.test_subset]
        truth = y[mask].astype(int)
        pred = z[row.training + "_" + row.unit][mask]
        before = z[row.training + "_g"][mask]
        cm = np.bincount(truth * 6 + pred,minlength=36).reshape(6,6)
        assert (row.correct,row.test_rows,row.changed_vs_g) == (np.trace(cm),cm.sum(),np.sum(pred!=before))
        assert row.correct_to_wrong_vs_g == np.sum((before==truth)&(pred!=truth))
        assert row.wrong_to_correct_vs_g == np.sum((before!=truth)&(pred==truth))
        np.testing.assert_allclose(row.accuracy,np.trace(cm)/cm.sum(),atol=6e-10,rtol=0)
        if np.isfinite(row.macro_f1):
            np.testing.assert_allclose(row.macro_f1,(2*np.diag(cm)/(cm.sum(axis=0)+cm.sum(axis=1))).mean(),
                                       atol=6e-10,rtol=0)
    support = np.bincount(which)
    rng = np.random.default_rng(2718)
    weights = np.vstack((np.ones(len(people),dtype=int),
                         rng.multinomial(len(people),np.full(len(people),1/len(people)),size=2000)))
    contrasts, cells = {}, {}
    for d in ("full","dedup"):
        for unit in ("g","si"):
            k = d + "_" + unit
            correct = z[k]==y
            count = np.bincount(which,weights=correct.astype(int))
            cells[k] = 100*(weights @ count)/(weights @ support)
    for d in ("full","dedup"):
        contrasts[d + "_si_minus_g_pp"] = cells[d+"_si"] - cells[d+"_g"]
    for unit in ("g","si"):
        contrasts["remove_copy_" + unit + "_pp"] = cells["dedup_"+unit]-cells["full_"+unit]
    contrasts["change_si_minus_g_after_removal_pp"] = contrasts["dedup_si_minus_g_pp"] - contrasts["full_si_minus_g_pp"]
    effects = [(name,v[0],*np.percentile(v[1:],[2.5,97.5])) for name,v in contrasts.items()]
    out = pd.DataFrame(effects,columns=["contrast","estimate_pp","low_pp","high_pp"])
    out.to_csv(HERE / "paired_accuracy_effects.csv",index=False,float_format="%.6f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
