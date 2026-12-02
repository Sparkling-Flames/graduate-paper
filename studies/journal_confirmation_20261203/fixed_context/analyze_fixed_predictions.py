"""Independent verification and retrospective task/platform sensitivity analysis.

Inputs are committed predictions, not raw signals. No estimator is fitted here.
All confidence intervals condition on the recorded models, pairings, and windows.
The 6-class analysis merges both truth and predicted composite labels; it does not
estimate the behavior of a newly trained 6-class classifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform as platform_module
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def one_f1(y, p, classes):
    cm = np.bincount(classes * y + p, minlength=classes**2).reshape(classes, classes)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return np.divide(200.0 * np.diag(cm), den, out=np.zeros(classes), where=den > 0)


def class_curves(pred, truth, person, classes, weights):
    """Average per-class F1 across run axes, preserving each bootstrap sample."""
    pred = pred.reshape(2, -1, 2, 3, len(truth))
    out = np.zeros((2, 2, 3, len(weights), classes))
    person_count = weights.shape[1]
    true_count = np.bincount(person * classes + truth,
                             minlength=person_count * classes).reshape(person_count, classes)
    weighted_true = weights @ true_count
    for u, run, side, offset in np.ndindex(pred.shape[:-1]):
        p = pred[u, run, side, offset]
        correct = p == truth
        tp = np.bincount(person[correct] * classes + truth[correct],
                         minlength=person_count * classes).reshape(person_count, classes)
        pc = np.bincount(person * classes + p,
                         minlength=person_count * classes).reshape(person_count, classes)
        den = weighted_true + weights @ pc
        f = np.divide(200.0 * (weights @ tp), den,
                      out=np.zeros_like(den, dtype=float), where=den > 0)
        out[u, side, offset] += f / pred.shape[1]
    return out


def measures(curves):
    g = curves[1] - curves[0]
    same_ref, other_ref = g[:, 0]
    same_unused, other_unused = g[:, 1:].mean(axis=1)
    same = same_ref - same_unused
    other = other_ref - other_unused
    return {
        "same_referenced_gain": same_ref,
        "same_unused_gain": same_unused,
        "other_referenced_gain": other_ref,
        "other_unused_gain": other_unused,
        "same_reference_minus_unused": same,
        "other_reference_minus_unused": other,
        "interaction": same - other,
    }


def interval(v):
    return [float(v[0]), *map(float, np.quantile(v[1:], [.025, .975]))]


def main(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    root = repo / "studies/imu_next"
    learner = root / "fixed_audio_learners_20261203"
    index = pd.read_csv(learner / "test_index.csv")
    labels = index[["class_id", "label"]].drop_duplicates().sort_values("class_id")
    assert labels.class_id.tolist() == list(range(15))
    base = labels.label.str.split(" + ", regex=False).str[0]
    coarse_map, coarse_labels = pd.factorize(base, sort=True)
    assert len(coarse_labels) == 6
    labels = labels.assign(base_label=base, base_class_id=coarse_map)
    labels.to_csv(out / "label_mapping.csv", index=False)
    coverage = index.groupby("platform").agg(
        windows=("window", "size"), records=("record", "nunique"),
        pairs=("pair", "nunique"), people=("person", "nunique"), classes=("class_id", "nunique"))
    coverage.to_csv(out / "support.csv")
    index.groupby(["platform", "class_id", "label"]).agg(
        windows=("window", "size"), records=("record", "nunique"),
        pairs=("pair", "nunique"), people=("person", "nunique")) .to_csv(out / "class_support.csv")
    assert len(index) == 1236 and index.record.nunique() == 618 and index.pair.nunique() == 309
    assert index.person.nunique() == 55
    assert index.groupby("person").platform.nunique().max() == 1
    assert index.groupby("record").size().eq(2).all()
    assert index.groupby("pair").size().eq(4).all()

    models = ["extra8", "extra128", "rbf", "rbf_by_platform"]
    loaded = {}
    for model in models:
        with np.load(learner / (model + ".npz")) as z:
            p, y, who = (z[k].copy() for k in ("predictions", "truth", "person"))
        np.testing.assert_array_equal(y, index.class_id.to_numpy())
        np.testing.assert_array_equal(who, index.person.to_numpy())
        loaded[model] = (p, y, who)
    with np.load(root / "fixed_train_audio_20261202/predictions.npz") as z:
        for key, arr in zip(("predictions", "truth", "person"), loaded["extra8"]):
            np.testing.assert_array_equal(z[key], arr)
    with np.load(root / "fixed_posture_20261203/predictions.npz") as z:
        loaded["motionsense"] = tuple(z[k].copy() for k in ("predictions", "truth", "person"))

    original_checks, rebuilt_scores, original_rows, original_curves = [], [], [], {}
    for model, (pred, truth, person) in loaded.items():
        classes = len(np.unique(truth))
        people = len(np.unique(person))
        weights = np.vstack([np.ones(people, int), np.random.default_rng(2718).multinomial(
            people, np.full(people, 1 / people), 2000)])
        cc = class_curves(pred, truth, person, classes, weights)
        stats = measures(cc.mean(axis=-1))
        original_curves[model] = cc
        for metric, curve in stats.items():
            original_rows.append((model, metric, *interval(curve)))
        ref_file = (root / "fixed_posture_20261203/contrasts.csv" if model == "motionsense"
                    else learner / "contrasts.csv")
        reference = pd.read_csv(ref_file)
        if model != "motionsense":
            reference = reference[reference.model.eq(model)]
        reference = reference.set_index("source")
        for src, metric in (("same", "same_reference_minus_unused"),
                            ("other", "other_reference_minus_unused"), ("interaction", "interaction")):
            expected = reference.loc[src, ["effect_pp", "low_pp", "high_pp"]].to_numpy(float)
            actual = np.asarray(interval(stats[metric]))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
            original_checks.append(dict(model=model, check="original_contrast_" + src,
                                        max_abs_error=float(np.abs(actual - expected).max())))
        scores_path = (root / "fixed_posture_20261203/scores.csv" if model == "motionsense"
                       else learner / "scores.csv")
        score_reference = pd.read_csv(scores_path)
        if model != "motionsense":
            score_reference = score_reference[score_reference.model.eq(model)]
        actual_scores = np.array([one_f1(truth, p, classes).mean()
                                  for p in pred.reshape(-1, len(truth))])
        expected = score_reference["macro_f1_pct" if model == "motionsense" else "f1_pct"].to_numpy()
        np.testing.assert_allclose(actual_scores, expected, rtol=0, atol=1e-10)
        original_checks.append(dict(model=model, check="all_archived_per_run_scores",
                                    count=len(actual_scores), max_abs_error=float(np.abs(actual_scores - expected).max())))
        rebuilt_scores.extend((model, j, float(v)) for j, v in enumerate(actual_scores))
        print("Verified", model, "scores", len(actual_scores), flush=True)

    p = loaded["rbf_by_platform"][0]
    equal_pairs = int(np.prod(p.shape[1:]))
    np.testing.assert_array_equal(p[0], p[1])
    original_checks.append(dict(model="rbf_by_platform", check="unit_prediction_identity",
                                corresponding_predictions=equal_pairs, differing_predictions=0))
    pd.DataFrame(original_rows, columns=["model", "metric", "estimate_pp", "low_pp", "high_pp"]).to_csv(
        out / "original_reconstructed_intervals.csv", index=False)
    pd.DataFrame(rebuilt_scores, columns=["model", "flattened_cell", "f1_pct"]).to_csv(
        out / "original_reconstructed_scores.csv", index=False)

    # Retrospective supplementary analysis. Resample participants within platform,
    # using the same draws for every model, representation and label granularity.
    masks = {"all": np.ones(len(index), bool)}
    masks.update({s: index.platform.eq(s).to_numpy() for s in ("android", "iphone")})
    group_info = {}
    rng = np.random.default_rng(2026120201)
    for stratum, mask in masks.items():
        people, local_person = np.unique(index.person.to_numpy()[mask], return_inverse=True)
        n = len(people)
        weights = (np.random.default_rng(2718).multinomial(n, np.full(n, 1/n), 2000)
                   if stratum == "all" else rng.multinomial(n, np.full(n, 1/n), 2000))
        group_info[stratum] = local_person, np.vstack([np.ones(n, int), weights])
    summary, per_class, omission, stored = [], [], [], {}
    for model in ("extra8", "extra128", "rbf"):
        pred, truth, _ = loaded[model]
        for taxonomy in ("composite15", "base6"):
            pp, yy = ((pred, truth) if taxonomy == "composite15" else (coarse_map[pred], coarse_map[truth]))
            class_names = labels.label.to_numpy() if taxonomy == "composite15" else coarse_labels.to_numpy()
            classes = len(class_names)
            for stratum, mask in masks.items():
                person, weights = group_info[stratum]
                cc = (original_curves[model] if taxonomy == "composite15" and stratum == "all" else
                      class_curves(pp[..., mask], yy[mask], person, classes, weights))
                stats = measures(cc.mean(axis=-1))
                stored[model, taxonomy, stratum] = stats
                for metric, curve in stats.items():
                    summary.append((model, taxonomy, stratum, metric, *interval(curve)))
                per = measures(cc[..., 0, :])
                for k, label in enumerate(class_names):
                    per_class.append((model, taxonomy, stratum, k, label,
                                      int((yy[mask] == k).sum()), *[float(v[k]) for v in per.values()]))
                    for metric in ("same_referenced_gain", "same_unused_gain", "interaction"):
                        # Excludes one class from the macro average, retains all rows.
                        val = (per[metric].sum() - per[metric][k]) / (classes - 1)
                        omission.append((model, taxonomy, stratum, label, metric, float(val)))
                print("Analyzed", model, taxonomy, stratum, flush=True)

            # A sensitivity estimand: equal average of the two platform-specific
            # macro F1 scores. It is not the original pooled metric.
            balanced = {k: (stored[model, taxonomy, "android"][k] + stored[model, taxonomy, "iphone"][k]) / 2
                        for k in stored[model, taxonomy, "android"]}
            stored[model, taxonomy, "platform_equal_weight"] = balanced
            for metric, curve in balanced.items():
                summary.append((model, taxonomy, "platform_equal_weight", metric, *interval(curve)))

    differences = []
    for model in ("extra8", "extra128", "rbf"):
        for taxonomy in ("composite15", "base6"):
            for metric in ("same_referenced_gain", "same_unused_gain", "interaction"):
                d = stored[model, taxonomy, "iphone"][metric] - stored[model, taxonomy, "android"][metric]
                differences.append((model, taxonomy, "iphone_minus_android", metric, *interval(d)))

    seed_directions = []
    for model in ("extra8", "extra128"):
        pred, truth, _ = loaded[model]
        for stratum, mask in masks.items():
            arr = np.array([one_f1(truth[mask], p[mask], 15).mean()
                            for p in pred.reshape(-1, len(truth))]).reshape(pred.shape[:-1])
            gain = arr[1] - arr[0]  # rotation, seed, side, offset
            seed_gain = gain.mean(axis=0)
            ref = seed_gain[:, 0, 0]
            unused = seed_gain[:, 0, 1:].mean(axis=-1)
            interaction = (seed_gain[:, 0, 0] - seed_gain[:, 0, 1:].mean(axis=-1)
                           - seed_gain[:, 1, 0] + seed_gain[:, 1, 1:].mean(axis=-1))
            seed_directions.append((model, stratum, len(ref), int(((ref < 0) & (unused > 0)).sum()),
                                    int((interaction < 0).sum()), float(ref.min()), float(ref.max()),
                                    float(unused.min()), float(unused.max())))

    columns = ["model", "taxonomy", "stratum", "metric", "estimate_pp", "low_pp", "high_pp"]
    pd.DataFrame(summary, columns=columns).to_csv(out / "supplement_platform_taxonomy.csv", index=False)
    pd.DataFrame(differences, columns=columns).to_csv(out / "supplement_platform_differences.csv", index=False)
    pd.DataFrame(per_class, columns=["model", "taxonomy", "stratum", "class_id", "label", "test_windows",
                                     *measures(original_curves["extra128"].mean(axis=-1))]).to_csv(
        out / "supplement_class_effects.csv", index=False)
    pd.DataFrame(omission, columns=["model", "taxonomy", "stratum", "excluded_from_macro_label", "metric", "estimate_pp"]).to_csv(
        out / "supplement_omit_one_label.csv", index=False)
    pd.DataFrame(seed_directions, columns=["model", "stratum", "seeds", "seed_averaged_reversals",
                                           "negative_interaction_seeds", "ref_gain_min", "ref_gain_max",
                                           "unused_gain_min", "unused_gain_max"]).to_csv(
        out / "supplement_seed_directions.csv", index=False)
    np.savez_compressed(out / "supplement_bootstrap_draws.npz", **{
        "__".join((model, taxonomy, stratum, metric)): value
        for (model, taxonomy, stratum), stats in stored.items() for metric, value in stats.items()})
    recorded_files = [learner / (m + ".npz") for m in models]
    recorded_files += [learner / "test_index.csv", learner / "scores.csv", learner / "contrasts.csv",
                       root / "fixed_train_audio_20261202/predictions.npz",
                       root / "fixed_posture_20261203/predictions.npz",
                       root / "fixed_posture_20261203/scores.csv",
                       root / "fixed_posture_20261203/contrasts.csv"]
    pinned_object = subprocess.run(["git", "cat-file", "-t", "52ec77919f8129867bec91ec17a6f4c18a313f4f"],
                                    cwd=repo, capture_output=True, text=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    checks = dict(analysis_type="verification_and_new_saved_prediction_analysis_no_model_training",
                  input_head=head, original_checks=original_checks,
                  input_sha256={str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in recorded_files},
                  raw_refit_dependency_check=dict(pinned_commit="52ec77919f8129867bec91ec17a6f4c18a313f4f",
                                                 git_object_available=pinned_object.returncode == 0,
                                                 stderr=pinned_object.stderr.strip()),
                  python=platform_module.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  bootstrap_draws=2000, original_and_all_people_rng=2718,
                  supplemental_platform_rng=2026120201,
                  independent_test_people=55, independent_posture_test_people=24,
                  posture_test_windows=536, audio_test_windows=1236,
                  confidence_scope="Fixed fitted models, pairings, and windows; participant cluster resampling.",
                  supplement_status="Retrospective diagnostic, selected after original result inspection.")
    (out / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("All verifications passed; wrote", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.repo.resolve(), args.out.resolve())
