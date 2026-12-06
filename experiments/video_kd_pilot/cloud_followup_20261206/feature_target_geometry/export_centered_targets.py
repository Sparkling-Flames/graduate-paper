"""Prepare fold-specific, training-only centered caches for the unchanged trainer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output_dir = args.output or args.geometry / "targets"
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot = args.repo.resolve() / "experiments/video_kd_pilot"
    feature_path = pilot / "pretrained_teacher/features.npz"
    manifest_path = pilot / "grouped_v2/manifest.csv"
    provenance = json.loads((args.geometry / "provenance.json").read_text())
    assert provenance["feature_cache_sha256"] == sha(feature_path)
    assert provenance["manifest_sha256"] == sha(manifest_path)
    manifest = pd.read_csv(manifest_path)
    development = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    with np.load(feature_path, allow_pickle=False) as cache:
        clips, features = pd.Index(cache["clips"]), cache["x"]
    with np.load(args.geometry / "training_fold_means.npz", allow_pickle=False) as means:
        assert np.array_equal(means["folds"], np.arange(4))
        fold_means = means["mean"]
    records, memberships = [], []
    for fold in range(4):
        train = development.loc[development["fold"].ne(fold)]
        assert (train["fold"].ge(0) & train["fold"].ne(fold)).all()
        indexer = clips.get_indexer(train["clip"])
        assert (indexer >= 0).all()
        raw = features[indexer].astype(np.float64)
        mean = raw.reshape(-1, 512).mean(0)
        np.testing.assert_array_equal(mean, fold_means[fold])
        centered = (raw - mean).astype(np.float32)
        assert np.isfinite(centered).all() and np.linalg.norm(centered, axis=-1).min() > 0
        output = output_dir / f"centered_targets_fold{fold}.npz"
        np.savez(output, clips=train["clip"].to_numpy(dtype=str), x=centered,
                 training_mean=mean, fold=np.array(fold))
        records.append({"fold": fold, "training_clips": len(train), "views": 2, "dimensions": 512,
            "path": str(output.resolve()), "target_sha256": sha(output),
            "max_abs_remaining_mean_after_float32_cast": float(np.abs(centered.astype(np.float64).reshape(-1, 512).mean(0)).max()),
            "source_feature_sha256": provenance["feature_cache_sha256"],
            "means_sha256": sha(args.geometry / "training_fold_means.npz"),
            "source_manifest_sha256": provenance["manifest_sha256"],
            "exporter_sha256": sha(Path(__file__)),
            "contains_validation_or_heldout_rows": False,
            "student_training_performed": False})
        memberships.append(train[["clip", "group", "fold", "label"]].rename(columns={"fold": "clip_fold"}).assign(analysis_fold=fold))
    pd.DataFrame(records).to_csv(output_dir / "centered_target_caches.csv", index=False)
    pd.concat(memberships, ignore_index=True).to_csv(output_dir / "training_membership.csv", index=False)
    np.savez(output_dir / "training_fold_means.npz", folds=np.arange(4), mean=fold_means)
    print(pd.DataFrame(records)[["fold", "training_clips", "path", "max_abs_remaining_mean_after_float32_cast"]].to_string(index=False))


if __name__ == "__main__":
    main()
