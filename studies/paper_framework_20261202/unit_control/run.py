"""Post-hoc acc-only recording-swap diagnostic from an existing frozen feature cache."""
import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_functions(path):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"swap_sets", "fit_predict"}]
    assert len(functions) == 2
    namespace = {"np": np, "pd": pd, "ExtraTreesClassifier": ExtraTreesClassifier}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["swap_sets"], namespace["fit_predict"]


def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.inventory)
    assert len(meta) == 2874 and meta.record.nunique() == 958 and meta.person.nunique() == 56
    y, label_names = pd.factorize(meta.label, sort=True)
    assert len(label_names) == 15
    meta = meta.assign(label=y)
    with np.load(args.features) as cache:
        inputs = {"native": cache["timed_native"], "common_g": cache["timed_common_g"],
                  "rms": cache["timed_rms_normalized"]}
    for values in inputs.values():
        assert values.shape == (2874, 66) and np.isfinite(values).all()
    swap_sets, fit_predict = load_frozen_functions(args.review)
    test, plans = swap_sets(meta)
    assert len(test) == 1288 and all(len(train) == 1264 for train, _ in plans)
    assert meta.record.iloc[test].nunique() == 644 and meta.person.iloc[test].nunique() == 56
    truth = y[test]
    ids = meta.person.iloc[test].to_numpy()
    people = np.sort(np.unique(ids))
    labels = np.arange(len(label_names))
    scores, predictions, stats = [], [], []
    for seed in range(1, 21):
        for method, values in inputs.items():
            sibling, other = np.empty(len(test), dtype=int), np.empty(len(test), dtype=int)
            for train, seen in plans:
                prediction = fit_predict(values, y, train, test, seed)
                sibling[seen] = prediction[seen]
                other[~seen] = prediction[~seen]
            for condition, prediction in [("sibling", sibling), ("other_record", other)]:
                scores.append(dict(seed=seed, method=method, condition=condition,
                                   windows=len(test), people=len(people),
                                   macro_f1=f1_score(truth, prediction, labels=labels,
                                                     average="macro", zero_division=0),
                                   accuracy=accuracy_score(truth, prediction)))
                frame = meta.iloc[test][["record", "person", "platform", "win", "label"]].copy()
                frame["seed"], frame["method"], frame["condition"] = seed, method, condition
                frame["prediction"] = prediction
                predictions.append(frame)
                for person in people:
                    keep = ids == person
                    correct = keep & (truth == prediction)
                    tp = np.bincount(truth[correct], minlength=len(labels))
                    denom = (np.bincount(truth[keep], minlength=len(labels))
                             + np.bincount(prediction[keep], minlength=len(labels)))
                    stats.append((seed, method, condition, person, tp, denom))
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    summary = scores.groupby(["condition", "method"]).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_min=("macro_f1", "min"),
        macro_f1_max=("macro_f1", "max"), accuracy_mean=("accuracy", "mean"))
    summary.to_csv(out / "summary.csv")
    pivot = scores.pivot(index=["seed", "condition"], columns="method", values="macro_f1")
    effects = []
    for condition in ["sibling", "other_record"]:
        subset = pivot.xs(condition, level="condition")
        for comparison, a, b in [("common_g_minus_native", "common_g", "native"),
                                  ("rms_minus_common_g", "rms", "common_g")]:
            for seed, value in (subset[a] - subset[b]).items():
                effects.append(dict(seed=seed, condition=condition, comparison=comparison, delta=value))
    effects = pd.DataFrame(effects)
    for comparison in effects.comparison.unique():
        paired = effects[effects.comparison.eq(comparison)].pivot(index="seed", columns="condition", values="delta")
        extra = pd.DataFrame({"seed": paired.index, "condition": "other_minus_sibling", "comparison": comparison,
                              "delta": paired.other_record.to_numpy() - paired.sibling.to_numpy()})
        effects = pd.concat([effects, extra], ignore_index=True)
    effects.to_csv(out / "effects.csv", index=False)
    effect_summary = effects.groupby(["condition", "comparison"]).agg(
        mean=("delta", "mean"), minimum=("delta", "min"), maximum=("delta", "max"),
        positive_seeds=("delta", lambda x: int((x > 0).sum())), seeds=("delta", "size"))
    effect_summary.to_csv(out / "effect_summary.csv")

    data = pd.DataFrame(stats, columns=["seed", "method", "condition", "person", "tp", "denom"])
    weights = np.random.default_rng(2718).multinomial(len(people), np.repeat(1 / len(people), len(people)), size=2000)
    curves = {}
    for (condition, method), group in data.groupby(["condition", "method"]):
        curve = np.zeros(len(weights))
        for _, sample in group.groupby("seed"):
            sample = sample.set_index("person").loc[people]
            numerator = 2 * (weights @ np.stack(sample.tp))
            denominator = weights @ np.stack(sample.denom)
            curve += np.divide(numerator, denominator, out=np.zeros_like(denominator, dtype=float),
                               where=denominator > 0).mean(axis=1)
        curves[condition, method] = curve / group.seed.nunique()
    bootstrap_effects = {}
    for comparison, a, b in [("common_g_minus_native", "common_g", "native"),
                              ("rms_minus_common_g", "rms", "common_g")]:
        for condition in ["sibling", "other_record"]:
            bootstrap_effects[condition, comparison] = curves[condition, a] - curves[condition, b]
        bootstrap_effects["other_minus_sibling", comparison] = (
            bootstrap_effects["other_record", comparison] - bootstrap_effects["sibling", comparison])
    bounds = [(condition, comparison, *np.quantile(values, [.025, .975]))
              for (condition, comparison), values in bootstrap_effects.items()]
    pd.DataFrame(bounds, columns=["condition", "comparison", "low", "high"]).to_csv(
        out / "participant_intervals.csv", index=False)
    pd.DataFrame([dict(version=i, train_windows=len(train), train_records=meta.record.iloc[train].nunique(),
                       test_windows=len(test), sibling_test_windows=int(seen.sum()))
                  for i, (train, seen) in enumerate(plans)]).to_csv(out / "split_support.csv", index=False)
    provenance = {"status": "post-hoc same-cohort mechanism diagnostic, not external replication",
                  "files": {name: {"path": str(path.resolve()), "sha256": sha256(path)}
                            for name, path in [("features", args.features), ("inventory", args.inventory),
                                                ("review_code", args.review), ("protocol", out / "protocol.md"),
                                                ("runner", Path(__file__))]},
                  "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                  "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
                  "label_names": list(label_names), "bootstrap": "2000 participant resamples; fixed models and recording pairs",
                  "feature_dimension": 66, "training_windows_per_version": 1264, "test_windows": 1288}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string())
    print(effect_summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args())
