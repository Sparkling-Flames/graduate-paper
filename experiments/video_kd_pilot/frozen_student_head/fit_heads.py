"""Refit two train-only linear readouts of frozen 32-D video student features.

No backbone update, BN refresh, teacher target, held-out clip or outer-validation
model selection is performed. Each original C1/CE/scaled/C01 frozen model gets
an L2 logistic 32-D readout and a positive one-dimensional affine margin readout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F


CONDITIONS = ("CE", "C1", "scaled_C1", "C01")
SEEDS = (20261121, 20261122, 20261123)
METHODS = ("linear32", "margin_affine")
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, .1, 1.)
POSITIVE_LOWER_BOUND = 1e-8
KKT_TOLERANCE = 2e-5
LOG19 = float(np.log(19.))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def margin(logits):
    values = np.asarray(logits, dtype=np.float64)
    return values[:, 1] - values[:, 0]


def binary_nll(score, labels):
    return np.logaddexp(0., (1 - 2 * np.asarray(labels, dtype=np.int64)) * score)


def score_metrics(score, labels):
    score, labels = np.asarray(score), np.asarray(labels, dtype=int)
    pred = score > 0
    wrong = pred != labels
    high = np.abs(score) >= LOG19
    return dict(f1_percent=100 * f1_score(labels, pred, average="macro"),
                auc=roc_auc_score(labels, score), nll=float(binary_nll(score, labels).mean()),
                accuracy_percent=float(100 * (~wrong).mean()), clips=len(labels),
                false_positives=int((wrong & (labels == 0)).sum()),
                false_negatives=int((wrong & (labels == 1)).sum()),
                errors=int(wrong.sum()), high_conf_errors=int((high & wrong).sum()),
                high_conf_predictions=int(high.sum()))


def objective(theta, x, labels, weights, lambda_l2):
    coefficient, intercept = theta[:-1], theta[-1]
    scores = x @ coefficient + intercept
    loss = np.dot(weights, binary_nll(scores, labels)) / weights.sum()
    residual = weights * (expit(scores) - labels) / weights.sum()
    derivative = np.r_[x.T @ residual + lambda_l2 * coefficient, residual.sum()]
    return float(loss + .5 * lambda_l2 * np.dot(coefficient, coefficient)), derivative


def fit_readout(raw, flipped, labels, lambda_l2, *, positive=False):
    """Fit standardization and logistic parameters on these training clips only."""
    raw, flipped = np.asarray(raw, dtype=np.float64), np.asarray(flipped, dtype=np.float64)
    assert raw.shape == flipped.shape and raw.ndim == 2
    labels = np.asarray(labels, dtype=int)
    assert len(labels) == len(raw) and set(labels) == {0, 1}
    x = np.concatenate([raw, flipped], axis=0)
    y = np.tile(labels, 2)
    weights = np.full(len(y), .5, dtype=np.float64)
    center = np.average(x, axis=0, weights=weights)
    variance = np.average((x - center) ** 2, axis=0, weights=weights)
    scale = np.sqrt(variance)
    constant = scale == 0
    scale[constant] = 1.
    z = (x - center) / scale
    theta = np.zeros(z.shape[1] + 1, dtype=np.float64)
    prevalence = np.average(y, weights=weights)
    theta[-1] = np.log(prevalence / (1 - prevalence))
    bounds = None
    if positive:
        assert z.shape[1] == 1
        theta[0] = POSITIVE_LOWER_BOUND
        bounds = [(POSITIVE_LOWER_BOUND, None), (None, None)]
    result = minimize(objective, theta, args=(z, y, weights, lambda_l2), jac=True,
                      method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=5000, ftol=1e-13, gtol=1e-8, maxls=50, maxcor=20))
    value, gradient = objective(result.x, z, y, weights, lambda_l2)
    projected = gradient.copy()
    at_lower_bound = positive and result.x[0] <= POSITIVE_LOWER_BOUND + 1e-12
    if at_lower_bound and projected[0] > 0:
        projected[0] = 0.
    max_kkt = float(np.max(np.abs(projected)))
    if not result.success or not np.isfinite(result.x).all() or max_kkt > KKT_TOLERANCE:
        raise RuntimeError(f"Convex fit failed: {result.message}; projected gradient={max_kkt}")
    raw_coefficient = result.x[:-1] / scale
    raw_intercept = float(result.x[-1] - np.dot(raw_coefficient, center))
    fitted_scores = x @ raw_coefficient + raw_intercept
    metadata = dict(lambda_l2=float(lambda_l2), positive_coefficient=positive,
                    success=bool(result.success), optimizer_message=str(result.message),
                    iterations=int(result.nit), function_evaluations=int(result.nfev),
                    objective=value, train_nll=float(np.average(binary_nll(fitted_scores, y), weights=weights)),
                    regularization_penalty=float(.5 * lambda_l2 * np.dot(result.x[:-1], result.x[:-1])),
                    gradient_max_absolute=float(np.max(np.abs(gradient))),
                    projected_gradient_max_absolute=max_kkt, kkt_tolerance=KKT_TOLERANCE,
                    positive_lower_bound=POSITIVE_LOWER_BOUND if positive else None,
                    positive_bound_active=bool(at_lower_bound), training_clips=len(labels),
                    training_views=len(y), total_training_weight=float(weights.sum()),
                    constant_training_dimensions=np.flatnonzero(constant).tolist())
    return dict(center=center, scale=scale, standardized_coefficient=result.x[:-1].copy(),
                standardized_intercept=float(result.x[-1]), raw_coefficient=raw_coefficient,
                raw_intercept=raw_intercept, metadata=metadata)


def inner_partition(train_rows, outer_fold):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=20261206 + outer_fold)
    assignment = np.full(len(train_rows), -1, dtype=int)
    for inner_fold, (train, val) in enumerate(splitter.split(
            np.zeros((len(train_rows), 1)), train_rows.label, train_rows.group)):
        assert not set(train_rows.iloc[train].group) & set(train_rows.iloc[val].group)
        assert set(train_rows.iloc[train].label) == set(train_rows.iloc[val].label) == {0, 1}
        assignment[val] = inner_fold
    assert set(assignment) == {0, 1, 2}
    assigned = train_rows.copy().assign(inner_fold=assignment)
    assert assigned.groupby("group").inner_fold.nunique().eq(1).all()
    return assigned


def select_and_refit(raw, flipped, labels, assignment, *, positive=False):
    records = []
    for penalty in LAMBDA_GRID:
        for inner_fold in range(3):
            train, val = assignment != inner_fold, assignment == inner_fold
            fitted = fit_readout(raw[train], flipped[train], labels[train], penalty, positive=positive)
            scores = raw[val].astype(np.float64) @ fitted["raw_coefficient"] + fitted["raw_intercept"]
            records.append(dict(inner_fold=inner_fold, lambda_l2=penalty,
                                validation_clips=int(val.sum()),
                                validation_nll=float(binary_nll(scores, labels[val]).mean()),
                                **{f"fit_{key}": value for key, value in fitted["metadata"].items()}))
    cv = pd.DataFrame(records)
    means = cv.groupby("lambda_l2").validation_nll.mean()
    best_value = float(means.min())
    selected = float(max(means.index[means <= best_value + 1e-12]))
    final = fit_readout(raw, flipped, labels, selected, positive=positive)
    final["metadata"].update(selected_inner_nll=float(means.loc[selected]),
                              inner_cv_folds=3, selection_rule="minimum equal-fold raw-view NLL; ties within 1e-12 choose larger L2",
                              standardization_scope="fit separately on each inner training raw/flip pair, then all outer training views")
    cv["selected_lambda"] = selected
    cv["selected"] = cv.lambda_l2.eq(selected)
    return final, cv


def linear_logits(features, weight, bias):
    inputs = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
    with torch.inference_mode():
        result = torch.cat([F.linear(batch, weight, bias) for batch in inputs.split(32)])
    return result.numpy()


def folded_state(original, coefficient, intercept):
    state = {name: value.clone() for name, value in original.items()}
    coefficient = np.asarray(coefficient, dtype=np.float64)
    assert coefficient.shape == (32,)
    state["head.weight"] = torch.from_numpy(np.stack([-coefficient / 2, coefficient / 2]).astype(np.float32))
    state["head.bias"] = torch.tensor([-intercept / 2, intercept / 2], dtype=torch.float32)
    assert all(torch.equal(value, original[name]) for name, value in state.items() if not name.startswith("head."))
    assert sum(value.numel() for name, value in state.items() if name.endswith((".weight", ".bias"))) == 19258
    return state


def verify_feature_membership(data, canonical, fold):
    rows = {}
    for role, held in (("train", False), ("val", True)):
        indices = data[f"{role}_indices"]
        expected = canonical[canonical.fold.eq(fold) if held else canonical.fold.ne(fold)]
        assert len(indices) == len(expected) and len(np.unique(indices)) == len(indices)
        actual = canonical.set_index("index", verify_integrity=True).loc[indices].reset_index()
        assert set(actual["index"]) == set(expected["index"])
        for key, column in (("y", "label"), ("group", "group"), ("clip", "clip")):
            np.testing.assert_array_equal(data[f"{role}_{key}"], actual[column].to_numpy())
        assert data[f"{role}_raw"].shape == (len(actual), 32)
        assert data[f"{role}_logits_raw"].shape == (len(actual), 2)
        assert np.isfinite(data[f"{role}_raw"]).all()
        rows[role] = actual
    assert data["train_flip"].shape == data["train_raw"].shape
    assert data["train_logits_flip"].shape == data["train_logits_raw"].shape
    assert np.isfinite(data["train_flip"]).all()
    assert not set(rows["train"].group) & set(rows["val"].group)
    return rows


def process_one(repo, feature_folder, output, canonical, fold, condition, seed):
    started = time.monotonic()
    source_run = repo / "experiments/video_kd_pilot/teacher_scale_control/fits" / feature_folder.name
    checkpoint = source_run / "best.pt"
    identity = dict(fold=fold, condition=condition, seed=seed, features_sha256=sha(feature_folder / "features.npz"),
                    original_checkpoint_sha256=sha(checkpoint), script_sha256=sha(__file__),
                    lambda_grid=list(LAMBDA_GRID), positive_lower_bound=POSITIVE_LOWER_BOUND,
                    inner_folds=3, inner_split_seed=20261206+fold,
                    objective="sum(view_weight * binary_logloss)/sum(view_weight) + lambda_l2/2 * ||standardized_coefficient||^2",
                    view_weight=.5, intercept_penalized=False, class_balancing=False,
                    validation_selection=False, backbone_updated=False, bn_refreshed=False,
                    heldout_or_external_read=False, methods=["original", *METHODS],
                    torch=str(torch.__version__))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "done.json").exists():
        old = read_json(output / "done.json")
        if old["identity"] != identity:
            raise ValueError(f"Existing output belongs to a different fit: {output}")
        return old
    with np.load(feature_folder / "features.npz", allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    rows = verify_feature_membership(data, canonical, fold)
    original = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert original["head.weight"].shape == (2, 32)
    for role, view in (("train", "raw"), ("train", "flip"), ("val", "raw")):
        reconstructed = linear_logits(data[f"{role}_{view}"], original["head.weight"], original["head.bias"])
        reference = data[f"{role}_logits_{view}"]
        assert np.allclose(reconstructed, reference, atol=3e-6, rtol=3e-6), (role, view, "feature/head reconstruction")
        assert np.array_equal(reconstructed.argmax(1), reference.argmax(1))
    assignment = inner_partition(rows["train"], fold)
    assignment[["clip", "index", "label", "group", "fold", "inner_fold"]].to_csv(output / "inner_splits.csv", index=False)
    original_margin = margin(data["val_logits_raw"])
    metadata_columns = ["clip", "index", "label", "group", "fold"]
    baseline = rows["val"][metadata_columns].copy().assign(
        condition=condition, seed=seed, method="original", margin=original_margin,
        p=expit(original_margin), fit_margin_float64=original_margin,
        deployment_margin=original_margin, deployment_p=expit(original_margin))
    predictions = [baseline]
    metrics = [dict(method="original", **score_metrics(original_margin, data["val_y"]))]
    coefficients, cv_records, fit_records, deploy_records = {}, [], [], []
    for method in METHODS:
        if method == "linear32":
            raw, flipped = data["train_raw"], data["train_flip"]
        else:
            raw, flipped = margin(data["train_logits_raw"])[:, None], margin(data["train_logits_flip"])[:, None]
        fitted, cv = select_and_refit(raw, flipped, data["train_y"], assignment.inner_fold.to_numpy(),
                                     positive=method == "margin_affine")
        cv_records.append(cv.assign(method=method))
        if method == "linear32":
            effective_coefficient = fitted["raw_coefficient"]
            effective_intercept = fitted["raw_intercept"]
            ideal = data["val_raw"].astype(np.float64) @ effective_coefficient + effective_intercept
        else:
            slope = float(fitted["raw_coefficient"][0])
            offset = float(fitted["raw_intercept"])
            assert slope > 0
            ideal = slope * original_margin + offset
            effective_coefficient = slope * (original["head.weight"][1].double().numpy() - original["head.weight"][0].double().numpy())
            effective_intercept = slope * float(original["head.bias"][1].double() - original["head.bias"][0].double()) + offset
            fitted["metadata"].update(raw_margin_slope=slope, raw_margin_offset=offset,
                                      equivalent_original_margin_threshold=-offset / slope)
            assert roc_auc_score(data["val_y"], ideal) == roc_auc_score(data["val_y"], original_margin)
        fit_records.append(dict(method=method, **fitted["metadata"]))
        state = folded_state(original, effective_coefficient, effective_intercept)
        torch.save(state, output / f"{method}.pt")
        deployed = margin(linear_logits(data["val_raw"], state["head.weight"], state["head.bias"]))
        primary = deployed if method == "linear32" else ideal
        part = rows["val"][metadata_columns].copy().assign(
            condition=condition, seed=seed, method=method, margin=primary, p=expit(primary),
            fit_margin_float64=ideal, deployment_margin=deployed, deployment_p=expit(deployed))
        predictions.append(part)
        metrics.append(dict(method=method, **score_metrics(primary, data["val_y"])))
        deploy_records.append(dict(method=method, primary_score="canonical_float32_folded_head" if method == "linear32" else "positive_affine_of_original_margin_float64",
                                   float32_checkpoint_sha256=sha(output / f"{method}.pt"),
                                   maximum_absolute_margin_difference=float(np.max(np.abs(ideal - deployed))),
                                   maximum_absolute_probability_difference=float(np.max(np.abs(expit(ideal) - expit(deployed)))),
                                   classification_differences=int(((ideal > 0) != (deployed > 0)).sum()),
                                   ideal_auc=roc_auc_score(data["val_y"], ideal),
                                   deployed_auc=roc_auc_score(data["val_y"], deployed),
                                   backbone_and_bn_unchanged=True, model_parameters=19258))
        for key in ("center", "scale", "standardized_coefficient", "standardized_intercept", "raw_coefficient", "raw_intercept"):
            coefficients[f"{method}_{key}"] = np.asarray(fitted[key])
        coefficients[f"{method}_effective_feature_coefficient"] = effective_coefficient
        coefficients[f"{method}_effective_feature_intercept"] = np.asarray(effective_intercept)
        write_json(output / f"{method}_fit.json", fitted["metadata"])
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv.gz", index=False)
    pd.concat(cv_records, ignore_index=True).to_csv(output / "inner_cv.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(deploy_records).to_csv(output / "folding_checks.csv", index=False)
    np.savez_compressed(output / "head_coefficients.npz", **coefficients)
    result = dict(identity=identity, complete=True, model_parameters=19258,
                  training_clips=len(rows["train"]), validation_clips=len(rows["val"]),
                  training_material_groups=int(rows["train"].group.nunique()), validation_material_groups=int(rows["val"].group.nunique()),
                  inner_assignment_sha256=sha(output / "inner_splits.csv"),
                  inner_assignment_signature=hashlib.sha256(assignment[["index", "inner_fold"]].sort_values("index").to_csv(index=False).encode()).hexdigest(),
                  heads=fit_records, deployment=deploy_records, elapsed_seconds=time.monotonic()-started,
                  inner_selection_caveat="Backbone already saw all outer-training labels. Inner CV selects the head within that fixed representation; it is not full-pipeline nested cross-validation.",
                  original_sha256_after_fit=sha(checkpoint))
    assert result["original_sha256_after_fit"] == identity["original_checkpoint_sha256"]
    write_json(output / "done.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--features-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=1, type=int)
    args = parser.parse_args()
    repo, features, output = (p.resolve() for p in (args.repo, args.features_root, args.output))
    torch.set_num_threads(args.threads)
    manifest = pd.read_csv(repo / "experiments/video_kd_pilot/grouped_v2/manifest.csv")
    canonical = manifest[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)].copy()
    assert len(canonical) == 924 and canonical.group.nunique() == 80
    assert canonical.groupby("group").fold.nunique().eq(1).all()
    required = [features / f"fold{fold}_{condition}_seed{seed}" / "features.npz"
                for fold in range(4) for condition in CONDITIONS for seed in SEEDS]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ValueError(f"Frozen feature extraction incomplete: {len(missing)} of 48 missing")
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(primary_backbone_condition="C1", descriptive_backbone_conditions=["CE", "scaled_C1", "C01"],
                conditions=list(CONDITIONS), folds=list(range(4)), seeds=list(SEEDS), backbones=48,
                methods=["original", *METHODS], newly_fitted_heads=96,
                lambda_grid=list(LAMBDA_GRID), selection="3-fold grouped raw-view inner NLL, all fitting inside outer training clips",
                training_views="raw and horizontal flip, each weighted .5", label_source="hard training labels only",
                backbone_updated=False, bn_refreshed=False, outer_validation_for_selection=False,
                no_heldout_or_external_data=True, threads=args.threads,
                script_sha256=sha(__file__), source_feature_root=str(features), repo=str(repo))
    write_json(output / "planned_fits.json", plan)
    records = []
    with threadpool_limits(limits=args.threads):
        for condition in CONDITIONS:
            for fold in range(4):
                for seed in SEEDS:
                    name = f"fold{fold}_{condition}_seed{seed}"
                    result = process_one(repo, features / name, output / name, canonical, fold, condition, seed)
                    records.append(result)
                    write_json(output / "fit_inventory.json", records)
                    print(json.dumps(dict(completed=len(records), required=48, condition=condition, fold=fold, seed=seed,
                                          selected_penalties={h["method"]: h["lambda_l2"] for h in result["heads"]})), flush=True)
    signatures = pd.DataFrame([dict(fold=r["identity"]["fold"], signature=r["inner_assignment_signature"]) for r in records])
    assert signatures.groupby("fold").signature.nunique().eq(1).all()
    write_json(output / "completion.json", dict(complete=True, fitted_backbones=48, new_heads=96,
                                                common_inner_membership_across_conditions_and_seeds=True,
                                                script_sha256=sha(__file__)))


if __name__ == "__main__":
    main()
