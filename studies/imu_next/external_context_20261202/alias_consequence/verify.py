"""Verify the saved classifications and subgroup changes with confusion counts."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    raw = np.load(HERE / "predictions.npz")
    y = raw["truth"]
    copy, sitting = raw["copy"], raw["sitting"]
    masks = {"all":np.ones(len(y), dtype=bool), "copy":copy, "other_sitting":sitting & ~copy,
             "not_sitting":~sitting, "all_except_copy":~copy}
    classes = len(raw["label_names"])
    table = pd.read_csv(HERE / "scores.csv")
    assert len(y) == 2140 and classes == 6 and len(table) == 90
    for row in table.itertuples():
        key = f"{row.model}_{row.seed}_"
        mask = masks[row.test_group]
        p = raw[key + row.condition][mask]
        b = raw[key + "all"][mask]
        target = y[mask]
        cm = np.bincount(target*classes+p, minlength=classes**2).reshape(classes,classes)
        assert row.correct == np.trace(cm) and row.test_windows == cm.sum()
        assert row.changed == (b != p).sum()
        assert row.wrong_to_correct == ((p == target) & (b != target)).sum()
        assert row.correct_to_wrong == ((p != target) & (b == target)).sum()
        np.testing.assert_allclose(row.accuracy, np.trace(cm)/cm.sum(), atol=6e-10, rtol=0)
        if np.isfinite(row.macro_f1):
            f = (2*np.diag(cm)/(cm.sum(0)+cm.sum(1))).mean()
            np.testing.assert_allclose(row.macro_f1, f, atol=6e-10, rtol=0)
    print("Verified",len(table),"rows from discrete predictions")


if __name__ == "__main__":
    main()
