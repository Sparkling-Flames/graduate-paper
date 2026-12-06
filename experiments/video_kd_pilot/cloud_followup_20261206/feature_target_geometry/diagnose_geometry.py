"""Training-fold-only geometry of the existing 512-D raw/flip teacher targets.

No student training, validation scoring, target selection, or preprocessing change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def unit_rows(x):
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or np.any(norms <= 0):
        raise ValueError("Features/directions must be finite and nonzero")
    return x / norms[:, None], norms


def cosine_summary(values, prefix):
    quantiles = np.quantile(values, [0, .05, .10, .25, .5, .75, .90, .95, 1])
    names = ["min", "p05", "p10", "p25", "median", "p75", "p90", "p95", "max"]
    return {f"{prefix}_{key}": float(value) for key, value in zip(names, quantiles)} | {
        f"{prefix}_mean": float(np.mean(values)), f"{prefix}_std": float(np.std(values))}


def centered_spectrum(centered):
    # The common denominator cancels in explained variance ratios; no randomized PCA.
    gram = centered.T @ centered
    eigenvalues = np.linalg.eigvalsh(gram)[::-1].clip(min=0)
    total = eigenvalues.sum()
    if total <= 0:
        raise ValueError("No centered variation")
    ratios = eigenvalues / total
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    pilot = args.repo.resolve() / "experiments/video_kd_pilot"
    manifest_path = pilot / "grouped_v2/manifest.csv"
    feature_path = pilot / "pretrained_teacher/features.npz"
    manifest = pd.read_csv(manifest_path)
    development = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    if len(development) != 924 or set(development["fold"]) != {0, 1, 2, 3}:
        raise ValueError("Unexpected frozen RLVS development manifest")
    if not development["clip"].is_unique or not development.groupby("group")["fold"].nunique().eq(1).all():
        raise ValueError("Invalid clip/group membership")
    with np.load(feature_path, allow_pickle=False) as cache:
        clip_index = pd.Index(cache["clips"])
        if not clip_index.is_unique:
            raise ValueError("Duplicate feature-cache clip IDs")
        cached_features = cache["x"]
    if cached_features.shape != (len(clip_index), 2, 512):
        raise ValueError("Expected (clip, raw/flip, 512) teacher features")

    args.output.mkdir(parents=True, exist_ok=True)
    summaries, details, spectra, memberships, fold_means = [], [], [], [], []
    with threadpool_limits(limits=args.threads):
        for held_fold in range(4):
            train = development.loc[development["fold"].ne(held_fold)].copy()
            if not (train["fold"].ge(0) & train["fold"].ne(held_fold)).all():
                raise ValueError("Only this fold's training clips may enter geometry calculations")
            indices = clip_index.get_indexer(train["clip"])
            if np.any(indices < 0):
                raise ValueError("Missing training feature IDs")
            clip_features = cached_features[indices].astype(np.float64)
            x = clip_features.reshape(-1, 512)
            labels = np.repeat(train["label"].to_numpy(), 2)
            mean = x.mean(0)
            mean_direction = mean / np.linalg.norm(mean)
            unit, norms = unit_rows(x)
            cosine = unit @ mean_direction
            centered = x - mean
            centered_unit, centered_norms = unit_rows(centered)
            # For unit targets u_i, best constant-direction mean cosine is ||mean(u_i)||.
            # This identity directly measures how cheaply cosine loss can be reduced
            # without retaining clip-specific directions.
            resultant = float(np.linalg.norm(unit.mean(0)))
            centered_resultant = float(np.linalg.norm(centered_unit.mean(0)))
            raw_flip_cos = np.sum(unit[0::2] * unit[1::2], axis=1)
            centered_raw_flip_cos = np.sum(centered_unit[0::2] * centered_unit[1::2], axis=1)
            class_means = {label: x[labels == label].mean(0) for label in (0, 1)}
            within = x.copy()
            for label in (0, 1):
                within[labels == label] -= class_means[label]
            class_mean_cosine = np.dot(class_means[0], class_means[1]) / (
                np.linalg.norm(class_means[0]) * np.linalg.norm(class_means[1]))
            summary = {
                "fold": held_fold, "train_clips": len(train), "train_groups": train["group"].nunique(),
                "train_class0_clips": int(train["label"].eq(0).sum()),
                "train_class1_clips": int(train["label"].eq(1).sum()),
                "feature_observations": len(x), "feature_dimensions": 512,
                "train_mean_norm": float(np.linalg.norm(mean)),
                "raw_feature_norm_mean": float(norms.mean()),
                "centered_feature_norm_mean": float(centered_norms.mean()),
                "mean_energy_fraction": float(np.dot(mean, mean) / np.square(x).sum(1).mean()),
                "cosine_loss_constant_train_mean": float((1 - cosine).mean()),
                "best_constant_unit_cosine": resultant,
                "best_constant_unit_cosine_loss": 1 - resultant,
                "centered_best_constant_unit_cosine": centered_resultant,
                "centered_best_constant_unit_cosine_loss": 1 - centered_resultant,
                "class_mean_cosine": float(class_mean_cosine),
                "between_class_fraction_of_centered_energy": float(1 - np.square(within).sum() / np.square(centered).sum()),
                **cosine_summary(cosine, "cos_to_train_mean"),
                **cosine_summary(raw_flip_cos, "raw_flip_cos"),
                **cosine_summary(centered_raw_flip_cos, "centered_raw_flip_cos"),
            }
            for name, matrix in {
                "all_train_centered": centered,
                "within_class_pooled_centered": within,
                "class0_centered": x[labels == 0] - class_means[0],
                "class1_centered": x[labels == 1] - class_means[1],
            }.items():
                ratios = centered_spectrum(matrix)
                cumulative = ratios.cumsum()
                summary[f"{name}_pca32_explained"] = float(cumulative[31])
                summary[f"{name}_pca1_explained"] = float(ratios[0])
                summary[f"{name}_dimensions_for_90pct"] = int(np.searchsorted(cumulative, .9) + 1)
                spectra.append(pd.DataFrame({"fold": held_fold, "scope": name,
                    "observations": len(matrix), "component": np.arange(1, 513),
                    "explained_variance_ratio": ratios, "cumulative_explained": cumulative}))
            summaries.append(summary)
            fold_means.append(mean)
            details.append(pd.DataFrame({
                "fold": held_fold, "clip": np.repeat(train["clip"].to_numpy(), 2),
                "group": np.repeat(train["group"].to_numpy(), 2),
                "clip_fold": np.repeat(train["fold"].to_numpy(), 2), "label": labels,
                "view": np.tile(["raw", "flip"], len(train)), "feature_norm": norms,
                "cos_to_train_mean": cosine, "centered_feature_norm": centered_norms,
            }))
            memberships.append(train[["clip", "group", "fold", "label"]].rename(columns={"fold": "clip_fold"}).assign(analysis_fold=held_fold))

    pd.DataFrame(summaries).to_csv(args.output / "fold_summary.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(args.output / "training_feature_geometry.csv.gz", index=False)
    pd.concat(spectra, ignore_index=True).to_csv(args.output / "centered_pca_spectrum.csv", index=False)
    membership = pd.concat(memberships, ignore_index=True)
    membership.to_csv(args.output / "training_membership.csv", index=False)
    np.savez(args.output / "training_fold_means.npz", folds=np.arange(4), mean=np.stack(fold_means))
    metadata = {
        "scope": "Per-fold training clips only: dataset=rlvs_full, clip_fold>=0, clip_fold!=analysis_fold",
        "views": ["raw", "flip"], "view_weighting": "equal per clip and per view",
        "observations_not_independent": "Two views per clip; folds share training clips. No inferential p-values or CIs.",
        "features_source": str(feature_path),
        "feature_cache_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "membership_sha256": hashlib.sha256(membership.to_csv(index=False).encode()).hexdigest(),
        "numpy": np.__version__, "pandas": pd.__version__, "blas_threads": args.threads,
        "pca_method": "float64 eigvalsh of exact centered Gram matrix; negative numerical eigenvalues clipped at zero",
        "mean_direction": "normalize(mean of unnormalized 512-D training features, both views)",
        "centered_targets": "training feature minus its fold training mean; no validation centering or tuning",
        "validation_or_heldout_metrics_used": False,
        "student_training_performed": False,
        "architecture_or_active_training_code_modified": False,
    }
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    columns = ["fold", "train_clips", "cos_to_train_mean_mean", "cos_to_train_mean_median",
        "cosine_loss_constant_train_mean", "centered_best_constant_unit_cosine",
        "all_train_centered_pca32_explained", "within_class_pooled_centered_pca32_explained"]
    print(pd.DataFrame(summaries)[columns].to_string(index=False))


if __name__ == "__main__":
    main()
