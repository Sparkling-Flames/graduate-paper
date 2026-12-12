"""Paired participant bootstrap of two audio substitutions on the original macro F1."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
sys.path.insert(0, str(STUDY))
from score import f1_curve

CONDITIONS = ("shift_1", "shift_85", "foreign_near", "foreign_far")
B = 10_000
SEED = 2718


def check_sources(record, person, truth):
    windows = pd.DataFrame({"record": record, "person": person, "class_id": truth})
    targets = windows.drop_duplicates().set_index("record").sort_index()
    assert targets.index.is_unique
    pairs = pd.read_csv(STUDY / "audio_pairs.csv")
    sources = pairs[pairs.condition.isin(CONDITIONS)].set_index(["rotation", "record", "condition"]).sort_index()
    assert sources.index.is_unique
    for name, shared in zip(CONDITIONS, (83, 0, 0, 0)):
        selected = sources.xs(name, level="condition")
        records = selected.index.get_level_values("record")
        assert len(selected) == 3 * len(targets) and (selected.shared_frames == shared).all()
        np.testing.assert_array_equal(selected[["person", "class_id"]], targets.loc[records].values)
        np.testing.assert_array_equal(selected[["person", "class_id"]], targets.loc[selected.donor_record].values)
        if name.startswith("shift"):
            np.testing.assert_array_equal(records, selected.donor_record)
        else:
            assert (records != selected.donor_record).all()
    donors = sources.donor_record.unstack("condition")
    np.testing.assert_array_equal(donors.foreign_near, donors.foreign_far)
    distances = sources.distance.unstack("condition")
    assert (distances.foreign_near <= distances.foreign_far).all()


def summarize():
    with np.load(STUDY / "predictions.npz") as archive:
        pred, truth, person, record = (archive[k] for k in ("predictions", "truth", "person", "record"))
        conditions, models, units = (archive[k].tolist() for k in ("conditions", "models", "units"))
        classes = len(archive["labels"])
        assert units == ["native", "common_g"] and classes == 15
    check_sources(record, person, truth)
    n = len(np.unique(person))
    np.testing.assert_array_equal(np.unique(person), np.arange(n))
    boot = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), B)
    weights = np.vstack((np.ones(n), boot))
    reference = pd.read_csv(STUDY / "scores.csv").set_index(["model", "condition"])
    rows = []
    for mi, model in enumerate(models):
        scores = {}
        for name in CONDITIONS:
            per_unit = pred[mi, :, :, :, conditions.index(name), :]
            assert np.all(per_unit >= 0)
            scores[name] = np.stack([f1_curve(truth, p.reshape(-1, len(truth)), person, weights, classes)
                                     for p in per_unit])
            np.testing.assert_allclose(scores[name][:, 0], reference.loc[(model, name), ["native_f1", "common_g_f1"]],
                                       rtol=0, atol=1e-7)
        reuse = scores["shift_1"] - scores["shift_85"]
        other = scores["foreign_near"] - scores["foreign_far"]
        reuse_gap = reuse[0] - reuse[1]
        other_gap = other[0] - other[1]
        estimates = [("same_83_minus_0", units[i], reuse[i]) for i in range(len(units))]
        estimates.extend(("other_near_minus_far", units[i], other[i]) for i in range(len(units)))
        estimates.extend([("same_83_minus_0", "native_minus_common_g", reuse_gap),
                          ("other_near_minus_far", "native_minus_common_g", other_gap),
                          ("same_gain_minus_other_gain", "native_minus_common_g", reuse_gap - other_gap)])
        for contrast, metric, draws in estimates:
            lo95, lo90, hi90, hi95 = np.percentile(draws[1:], [2.5, 5, 95, 97.5])
            result = dict(model=model, contrast=contrast, metric=metric, estimate_pp=draws[0], lo95=lo95,
                          hi95=hi95, lo90=lo90, hi90=hi90)
            if contrast == "same_gain_minus_other_gain":
                # Two tree sizes are the complete family. Each marginal interval has 97.5% coverage.
                result["family_lo95"], result["family_hi95"] = np.percentile(draws[1:], [1.25, 98.75])
            if contrast == "other_near_minus_far" and metric == "native_minus_common_g":
                result["symmetric_margin_infimum_pp"] = max(abs(lo90), abs(hi90))
            rows.append(result)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "paired_contrasts.csv", index=False, float_format="%.8f")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}", na_rep=""))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        summarize()
