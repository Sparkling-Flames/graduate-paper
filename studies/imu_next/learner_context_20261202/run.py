"""Change the learner in the frozen ExtraSensory recording-swap comparison."""
from pathlib import Path
import sys

from joblib import parallel_backend
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent / "review_20261202"
sys.path.insert(0, str(REVIEW))
from review import fit_predict, prepare, swap_sets

MODELS = {"extra8": range(1, 6), "extra128": range(1, 6),
          "rbf": [0], "rbf_by_platform": [0]}


def standardized(x, train, platform, by_platform):
    result = StandardScaler().fit(x[train]).transform(x)
    if by_platform:
        for group in np.unique(platform):
            rows = platform == group
            fit_rows = train[rows[train]]
            scaler = StandardScaler().fit(x[fit_rows, :66])
            result[rows, :66] = scaler.transform(x[rows, :66])
    return result


def predict(model, seed, values, train, test, y):
    if model == "extra8":
        return fit_predict(values, y, train, test, seed)
    if model == "extra128":
        classifier = ExtraTreesClassifier(n_estimators=128, criterion="entropy",
                                         class_weight="balanced", max_features="sqrt",
                                         random_state=seed, n_jobs=1)
    else:
        classifier = SVC(C=1, gamma="scale", kernel="rbf", class_weight="balanced")
    return classifier.fit(values[train], y[train]).predict(values[test])


def bootstrap_macro(truth, predicted, person, n_class, weights):
    n_person = weights.shape[1]
    def count(labels, mask):
        cells = person[mask] * n_class + labels[mask]
        return np.bincount(cells, minlength=n_person * n_class).reshape(n_person, n_class)
    all_rows = np.ones(len(truth), bool)
    num = 2 * (weights @ count(truth, truth == predicted))
    den = weights @ (count(truth, all_rows) + count(predicted, all_rows))
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0).mean(axis=1)


def run(cache):
    with parallel_backend("threading"):
        meta, features = prepare(cache)
    y, labels = pd.factorize(meta.label, sort=True)
    platform = meta.platform.to_numpy()
    test, plans = swap_sets(meta)
    assert len(labels) == 15 and len(test) == 1288 and all(len(train) == 1264 for train, _ in plans)
    assert meta.record.iloc[test].nunique() == 644 and meta.person.iloc[test].nunique() == 56
    shared = np.intersect1d(plans[0][0], plans[1][0])
    keys = ["person", "label", "platform", "win"]
    pairs = [meta.loc[np.setdiff1d(train, shared)].sort_values(["person", "label"]) for train, _ in plans]
    pd.testing.assert_frame_equal(pairs[0][keys].reset_index(drop=True), pairs[1][keys].reset_index(drop=True))
    assert len(shared) == 942 and all(len(rows) == 322 for rows in pairs)
    first, second = (group.index.to_numpy() for group in pairs)

    people, person = np.unique(meta.person.iloc[test], return_inverse=True)
    weights = np.random.default_rng(2718).multinomial(len(people), np.full(len(people), 1 / len(people)), size=2000)
    scores, scale_rows, agreement = [], [], []
    curves = {}
    for exchange in (False, True):
        native_scaled, native_pred = {}, {}
        for unit in ("native", "common_g"):
            x = features["full_" + unit].copy()
            if exchange:
                x[first, 66:] = features["context"][second]
                x[second, 66:] = features["context"][first]
            for model, seeds in MODELS.items():
                values = []
                for side, (train, _) in enumerate(plans):
                    z = standardized(x, train, platform, model == "rbf_by_platform") if model.startswith("rbf") else x
                    if model == "rbf_by_platform":
                        if unit == "native":
                            native_scaled[side] = z.copy()
                        else:
                            for split, idx in [("train", train), ("test", test)]:
                                diff = np.abs(z[idx, :66] - native_scaled[side][idx, :66])
                                scale_rows.append((exchange, side, split, len(idx), diff.max(), np.quantile(diff, .99)))
                    values.append(z)
                for seed in seeds:
                    combined = np.full((2, len(test)), -1)
                    for z, (train, same) in zip(values, plans):
                        pred = predict(model, seed, z, train, test, y)
                        combined[0, same] = pred[same]
                        combined[1, ~same] = pred[~same]
                    assert (combined >= 0).all()
                    for idx, pred in enumerate(combined):
                        same_acc = idx == 0
                        same_context = same_acc != exchange
                        key = (model, same_acc, same_context, unit)
                        truth = y[test]
                        score = f1_score(truth, pred, labels=np.arange(len(labels)), average="macro", zero_division=0)
                        scores.append((model, seed, same_acc, same_context, unit, score))
                        curve = bootstrap_macro(truth, pred, person, len(labels), weights)
                        curves[key] = curves.get(key, 0) + curve / len(seeds)
                        if model == "rbf_by_platform":
                            if unit == "native":
                                native_pred[idx] = pred.copy()
                            else:
                                agreement.append((same_acc, same_context, len(truth), int((native_pred[idx] == pred).sum())))

    frame = pd.DataFrame(scores, columns=["model", "seed", "same_acc", "same_context", "unit", "macro_f1"])
    key = ["unit", "same_acc", "same_context", "seed"]
    existing = pd.read_csv(REVIEW / "context_swap_scores.csv").set_index(key)
    replayed = frame[frame.model.eq("extra8")].set_index(key).macro_f1
    assert replayed.index.is_unique and len(replayed) == 40
    np.testing.assert_allclose(replayed, existing.loc[replayed.index].macro_f1, rtol=0, atol=1e-10)
    frame.to_csv(HERE / "scores.csv", index=False)
    pooled = frame.groupby(["model", "same_acc", "same_context", "unit"]).macro_f1.mean().unstack("unit")
    pooled["gain_pp"] = 100 * (pooled.common_g - pooled.native)
    effects = []
    shifts = {}
    for model in MODELS:
        gain = {(a, c): curves[model, a, c, "common_g"] - curves[model, a, c, "native"]
                for a in (False, True) for c in (False, True)}
        for (a, c), sample in gain.items():
            pooled.loc[(model, a, c), ["gain_low_pp", "gain_high_pp"]] = 100 * np.quantile(sample, [.025, .975])
        for a in (False, True):
            contrast = 100 * (gain[a, True] - gain[a, False])
            point = pooled.loc[(model, a, True), "gain_pp"] - pooled.loc[(model, a, False), "gain_pp"]
            shifts[model, a] = point, contrast
            effects.append((model, a, point, *np.quantile(contrast, [.025, .975])))
    pooled.to_csv(HERE / "summary.csv")
    pd.DataFrame(effects, columns=["model", "same_acc", "shared_context_effect_pp", "low", "high"]).to_csv(
        HERE / "context_effect.csv", index=False)
    learner_differences = []
    for a in (False, True):
        tree, tree_samples = shifts["extra128", a]
        rbf, rbf_samples = shifts["rbf", a]
        learner_differences.append((a, tree - rbf, *np.quantile(tree_samples - rbf_samples, [.025, .975])))
    pd.DataFrame(learner_differences, columns=["same_acc", "extra128_minus_rbf_effect_pp", "low", "high"]).to_csv(
        HERE / "learner_difference.csv", index=False)
    pd.DataFrame(scale_rows, columns=["swapped", "training_side", "split", "windows", "max_abs_z_diff", "p99_abs_z_diff"]).to_csv(
        HERE / "platform_scaling.csv", index=False)
    pd.DataFrame(agreement, columns=["same_acc", "same_context", "windows", "same_unit_prediction"]).to_csv(
        HERE / "platform_agreement.csv", index=False)
    print(pooled.round(4).to_string(), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
