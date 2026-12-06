"""Pair stored development decisions; this audit never fits a model."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parent


def main():
    raw = pd.read_csv(ROOT / "development_predictions.csv.gz")
    keys = ["rule", "clip", "fold", "seed"]
    left = raw.loc[raw["T"].eq(2)].set_index(keys).sort_index()
    right = raw.loc[raw["T"].eq(8)].set_index(keys).sort_index()
    assert left.index.is_unique and left.index.equals(right.index)
    shared = ["label", "group", "ce", "teacher"]
    pd.testing.assert_frame_equal(left[shared], right[shared])
    rows = left[shared].rename(columns={"ce": "ce_p", "teacher": "teacher_margin"}).copy()
    rows["teacher_p"] = expit(rows.teacher_margin)
    rows["teacher_correct"] = rows.teacher_margin.gt(0).eq(rows.label)
    rows["ce_correct"] = rows.ce_p.gt(.5).eq(rows.label)
    for name, block in [("t2", left), ("t8", right)]:
        rows[name+"_epoch"] = block.epoch
        rows[name+"_p"] = block.p
        rows[name+"_correct"] = block.p.gt(.5).eq(rows.label)
    rows["change"] = np.select(
        [~rows.t2_correct & rows.t8_correct, rows.t2_correct & ~rows.t8_correct, rows.t2_correct],
        ["fixed", "new_error", "both_right"], default="both_wrong")
    rows = rows.reset_index()
    assert rows.groupby(["rule", "seed"]).size().eq(924).all()
    rows.to_csv(ROOT / "t2_t8_decisions.csv.gz", index=False)
    clips = rows.query("rule=='fixed30'").groupby(["clip", "label", "group", "fold"])
    counts = clips.change.value_counts().unstack(fill_value=0)
    assert counts.sum(axis=1).eq(3).all() and clips.teacher_margin.nunique().eq(1).all()
    counts = counts.join(clips[["teacher_p", "teacher_correct"]].first())
    counts = counts.loc[counts.fixed.add(counts.new_error).gt(0)]
    counts.sort_values(["label", "new_error", "fixed", "clip"], ascending=[True,False,False,True]).to_csv(
        ROOT / "t2_t8_changed_clips.csv", encoding="utf-8-sig")
    for rule, g in rows.groupby("rule"):
        print(rule)
        for name, sub in [("direct changes", g[g.change.isin(["fixed","new_error"])]),
                          ("T8 harmed CE", g[g.ce_correct & ~g.t8_correct])]:
            print(name)
            print(sub.groupby(["change","label","teacher_correct"]).agg(decisions=("seed","size"), clips=("clip","nunique")))
    print("counts reconciled")
    print(rows.query("rule=='fixed30'").groupby(["change","ce_correct","label"]).size())


if __name__ == "__main__":
    main()
