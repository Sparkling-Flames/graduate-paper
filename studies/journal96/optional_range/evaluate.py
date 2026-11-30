"""Apply existing leave-one-person-out thresholds to that person's optional activities."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
READING = HERE.parent / "reading"
sys.path.insert(0, str(READING))
from paired_range import seconds, threshold


def verify_thresholds():
    protocol = pd.read_csv(READING / "paired_seconds.csv.gz")
    cuts = pd.read_csv(READING / "thresholds.csv").query("target in [8, 9]")
    assert len(cuts) == 36 and not cuts.duplicated(["target", "heldout", "calibration"]).any()
    for row in cuts.itertuples():
        pool = protocol[protocol.user != row.heldout]
        assert pool.user.nunique() == 8 and row.heldout not in set(pool.user)
        calculated = threshold(pool.high >= row.target, pool[row.calibration])
        assert np.isclose(calculated, row.threshold, rtol=0, atol=1e-10)
    return cuts


def metrics(y, prediction):
    tp = int((y & prediction).sum())
    fp = int((~y & prediction).sum())
    fn = int((y & ~prediction).sum())
    def divide(a, b):
        return a / b if b else np.nan
    return dict(tp=tp, fp=fp, fn=fn, recall=divide(tp, tp+fn),
                precision=divide(tp, tp+fp), f1=divide(2*tp, 2*tp+fp+fn))


def run():
    cuts = verify_thresholds()
    data = seconds("Optional")
    scores, contrasts, validation = [], [], []
    for target in (9, 8):
        predictions = data.copy()
        predictions["gold"] = predictions.high >= target
        for calibration in ("sim", "physical"):
            by_person = cuts.query("target == @target and calibration == @calibration").set_index("heldout").threshold
            applied = predictions.user.map(by_person)
            assert applied.notna().all()
            predictions["cut_"+calibration] = applied
            predictions["pred_"+calibration] = predictions.physical >= applied
        predictions["target"] = target
        validation.append(predictions)
        for cols in ([], ["user"], ["activity"], ["site"], ["user","activity","site"]):
            groups = predictions.groupby(cols) if cols else [((), predictions)]
            for key, part in groups:
                index = key if isinstance(key,tuple) else (key,)
                info = dict(target=target, level="_".join(cols) or "all",
                            n=len(part), pos=int(part.gold.sum()), **dict(zip(cols,index)))
                for c in ("sim", "physical"):
                    scores.append(dict(**info, calibration=c, **metrics(part.gold,part["pred_"+c])))
                extra = part.pred_physical & ~part.pred_sim
                lost = ~part.pred_physical & part.pred_sim
                contrasts.append(dict(**info,extra_tp=(extra & part.gold).sum(),
                    extra_fp=(extra & ~part.gold).sum(),lost_tp=(lost & part.gold).sum(),
                    removed_fp=(lost & ~part.gold).sum()))
    pd.concat(validation,ignore_index=True).to_csv(HERE/"predictions.csv.gz",index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(HERE/"scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(HERE/"paired_differences.csv",index=False)
    print(scores.query("level=='all'").to_string(index=False))


if __name__ == "__main__":
    run()
