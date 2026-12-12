"""Joint participant-bootstrap bands for the two fixed forests and their interaction."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from score import f1_curve

SHIFTS = (85, 64, 48, 32, 16, 8, 1, 0)
MODELS = ("extra8", "extra128")
REPLICATES = 400_000
SEED = 20261210
BATCH = 1000
MC_GROUPS = 20


def simultaneous(estimate, draws):
    se = np.std(draws, axis=0, ddof=1)
    assert np.all(se > 0)
    max_deviation = np.max(np.abs((draws - estimate) / se), axis=(1, 2))
    critical = np.quantile(max_deviation, 0.95, method="higher")
    limits = np.stack([estimate - critical * se, estimate + critical * se])
    return limits, se, critical, max_deviation


def analyze():
    with np.load(STUDY / "predictions.npz") as archive:
        pred, truth, people = (archive[k] for k in ("predictions", "truth", "person"))
        conditions = archive["conditions"].tolist()
        n_classes = len(archive["labels"])
        np.testing.assert_array_equal(archive["models"], MODELS)
        np.testing.assert_array_equal(archive["units"], ["native", "common_g"])
    n_people = len(np.unique(people))
    np.testing.assert_array_equal(np.unique(people), np.arange(n_people))
    rng = np.random.default_rng(SEED)
    weights = np.vstack([np.ones(n_people),
                         rng.multinomial(n_people, np.full(n_people, 1 / n_people), REPLICATES)])
    # Row zero is the observed cohort. A bootstrap row is shared by every condition and model.
    gaps = np.empty((len(weights), len(MODELS), len(SHIFTS)))
    reference = pd.read_csv(STUDY / "scores.csv").set_index(["model", "condition"])
    support = pd.read_csv(STUDY / "support.csv").set_index("condition")
    frames = [max(0, 84 - shift) for shift in SHIFTS]
    for j, (shift, shared) in enumerate(zip(SHIFTS, frames)):
        condition = f"shift_{shift}"
        ci = conditions.index(condition)
        assert (support.loc[condition, ["min_shared_frames", "max_shared_frames"]] == shared).all()
        for m, model in enumerate(MODELS):
            units = pred[m, :, :, :, ci].reshape(2, -1, len(truth))
            assert np.all((units >= 0) & (units < n_classes))
            scores = np.empty((2, len(weights)))
            for start in range(0, len(weights), BATCH):
                batch = slice(start, start + BATCH)
                for u, p in enumerate(units):
                    scores[u, batch] = f1_curve(truth, p, people, weights[batch], n_classes)
            np.testing.assert_allclose(scores[:, 0], reference.loc[(model, condition), ["native_f1", "common_g_f1"]],
                                       atol=1e-7, rtol=0)
            gaps[:, m, j] = scores[0] - scores[1]

    effects = np.concatenate([gaps, gaps[:, 1:2] - gaps[:, :1]], axis=1)
    estimate = effects[0]
    draws = effects[1:]
    (lo, hi), se, critical, max_deviation = simultaneous(estimate, draws)
    exceed = REPLICATES - np.searchsorted(np.sort(max_deviation), np.abs(estimate / se))
    adjusted_p = (1 + exceed) / (1 + REPLICATES)
    # Recompute both the SE and the max quantile in independent Monte Carlo groups.
    group_limits = [simultaneous(estimate, part)[0] for part in np.split(draws, MC_GROUPS)]
    mc_se = np.std(group_limits, axis=0, ddof=1) / np.sqrt(MC_GROUPS)
    p_lo, p_hi = np.quantile(draws, [0.025, 0.975], axis=0)
    rows = []
    for j, shared in enumerate(frames):
        for m, name in enumerate((*MODELS, "extra128_minus_extra8")):
            rows.append((shared, name, estimate[m, j], se[m, j], lo[m, j], hi[m, j],
                         p_lo[m, j], p_hi[m, j], adjusted_p[m, j], mc_se[1, m, j]))
    table = pd.DataFrame(rows, columns=["shared_frames", "effect", "estimate_pp", "boot_se_pp",
                                       "sim_lo_pp", "sim_hi_pp", "pointwise_lo_pp", "pointwise_hi_pp",
                                       "p_max_adjusted", "mc_se_band_edge_pp"])
    table.to_csv(HERE / "simultaneous_bands.csv", index=False, float_format="%.8f")
    print(f"{REPLICATES:,} draws, seed {SEED}, 24-coordinate max statistic, critical value {critical:.6f}")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        analyze()
