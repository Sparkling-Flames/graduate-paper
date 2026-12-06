"""Audit saved curves and compare selected vs fixed-epoch students against the training teacher."""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from evaluate import curve_record, prediction_rows
from prepare import HERE, RESULTS
from target_alignment.run import MAPS, frames
from train import EPOCHS, Model, predict


def runs():
    records = []
    cohorts = ("results", "rlvs_expansion", "source_comparison", "target_alignment")
    for path in sorted(p for cohort in cohorts for p in (HERE/cohort).rglob("curves.csv")):
        folder = path.parent.relative_to(HERE)
        record = json.loads((path.parent / "done.json").read_text())
        curve = pd.read_csv(path, float_precision="round_trip")
        assert curve.epoch.tolist() == list(range(1, EPOCHS + 1)) and np.isfinite(curve).all().all()
        best = curve.sort_values(["val_f1", "val_nll", "epoch"], ascending=[False, True, True]).iloc[0]
        assert best.epoch == record["selected_epoch"]
        if "target_alignment" in folder.parts:
            source = "rlvs_full"
        else:
            source, = (p for p in folder.parts if p in {"hockey","owf","rlvs","rlvs_full"})
        mapping = next((k for k in MAPS if str(k) in folder.parts), 0)
        method = "shuffled" if mapping else record["method"]
        row = curve_record(source, method, record["seed"], record["selected_epoch"], curve)
        row.update(run=folder.as_posix(), mapping=mapping, width=record["width"],
                   budget="equal" if "equal_budget" in folder.parts else "natural",
                   late_f1_gap_pp=row["train_f1_26_30_pct"] - row["val_f1_26_30_pct"])
        records.append(row)
    return pd.DataFrame(records)


def compare_checkpoints(cohort):
    manifest = pd.read_csv(HERE / "source_comparison/manifest.csv")
    tests = dict(tuple(manifest[manifest.split.isin(["test","new_test"])].groupby("dataset")))
    original = pd.read_csv(HERE / "rlvs_expansion/manifest.csv")
    tests["owf563"] = original[original.split.eq("external_test") & original.dataset.eq("owf")]
    scores = []
    for target, part in tests.items():
        part = part.reset_index(drop=True)
        x = frames(part, part.dataset.iloc[0])
        for (budget, source), group in cohort.groupby(["budget","source"]):
            if target == "owf563" and (source, budget) != ("rlvs_full", "natural"):
                continue
            teacher, = group[group.method.eq("teacher")].itertuples()
            def evaluate(run, checkpoint):
                model = Model(run.width).to(device="cuda", memory_format=torch.channels_last_3d)
                model.load_state_dict(torch.load(HERE / run.run / f"{checkpoint}.pt", weights_only=True,
                                                 map_location="cpu"))
                epoch = EPOCHS if checkpoint == "last" else run.selected_epoch
                return prediction_rows(part, source, run.method, run.seed, checkpoint, epoch, predict(model,x))
            ref = evaluate(teacher, "best").p_positive
            for run in group[~group.method.eq("teacher")].itertuples():
                for checkpoint in ("best","last"):
                    pred = evaluate(run, checkpoint)
                    rho = [spearmanr(ref[ids], pred.p_positive[ids]).statistic
                           for ids in (pred.label.eq(0), pred.label.eq(1))]
                    scores.append(dict(budget=budget, source=source, target=target, clips=len(pred),
                                       method=run.method, seed=run.seed, mapping=run.mapping,
                                       run=run.run, checkpoint=checkpoint, rho=np.mean(rho),
                                       auc=roc_auc_score(pred.label,pred.p_positive),
                                       f1_pp=100*f1_score(pred.label,pred.prediction,average="macro")))
    return pd.DataFrame(scores)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    all_runs = runs()
    all_runs.to_csv(RESULTS / "overfit_all_runs.csv", index=False)
    values = compare_checkpoints(all_runs[all_runs.source.ne("rlvs")])
    methods = values.groupby(["budget","source","target","checkpoint","method"])[["rho","auc","f1_pp"]].mean()
    deltas = methods.xs("kd", level="method") - methods.xs("shuffled", level="method")
    for budget, directory in (("natural", HERE / "source_comparison"),
                              ("equal", HERE / "source_comparison/equal_budget")):
        original = pd.read_csv(directory / "comparisons.csv").query("baseline == 'shuffled'")
        expected = original.pivot(index=["source","target"], columns="metric", values="delta")
        measured = deltas.xs((budget, "best"), level=("budget","checkpoint"))
        measured = measured.drop(index="owf563", level="target", errors="ignore")
        np.testing.assert_allclose(measured[["auc","f1_pp"]], expected.loc[measured.index, ["auc","f1_pp"]],
                                   atol=1e-10)
    values.to_csv(RESULTS / "checkpoint_sensitivity.csv", index=False)
    deltas.to_csv(RESULTS / "checkpoint_contrasts.csv")
