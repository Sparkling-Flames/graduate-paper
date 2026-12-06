"""Fit C=.1 frozen-feature heads using outer-training clips; export training targets only."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    pilot = args.repo.resolve() / "experiments/video_kd_pilot"
    manifest_path = pilot / "grouped_v2/manifest.csv"
    features_path = pilot / "pretrained_teacher/features.npz"
    manifest = pd.read_csv(manifest_path)
    dev = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    assert len(dev) == 924 and set(dev["fold"]) == {0, 1, 2, 3}
    assert dev["clip"].is_unique and dev.groupby("group")["fold"].nunique().eq(1).all()
    with np.load(features_path, allow_pickle=False) as cache:
        ids = pd.Index(cache["clips"])
        assert ids.is_unique
        indices = ids.get_indexer(dev["clip"])
        assert (indices >= 0).all()
        features = cache["x"][indices]
    assert features.shape == (len(dev), 2, 512) and np.isfinite(features).all()
    args.output.mkdir(parents=True, exist_ok=True)
    outputs, memberships, heads = [], [], []
    for fold in range(4):
        train_mask = dev["fold"].ne(fold).to_numpy()
        part = dev.loc[train_mask].copy()
        assert (part["fold"].ge(0) & part["fold"].ne(fold)).all()
        x = features[train_mask].reshape(-1, 512)
        labels = np.repeat(part["label"].to_numpy(), 2)
        # Exactly the head prescription used in cloud_audit/gradient_probe.py.
        with threadpool_limits(limits=args.threads), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            head = LogisticRegression(C=.1, tol=1e-8, max_iter=5000).fit(x, labels)
        convergence = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
        if convergence or head.n_iter_.max() >= 5000:
            raise RuntimeError(f"C=.1 head did not converge in fold {fold}: {convergence}")
        assert np.array_equal(head.classes_, np.array([0, 1]))
        margin = head.decision_function(x).reshape(-1, 2)
        assert np.isfinite(margin).all()
        prediction = part[["clip", "group", "label", "fold"]].rename(columns={"fold": "clip_fold"}).assign(
            fold=fold, raw=margin[:, 0], flip=margin[:, 1])
        outputs.append(prediction)
        memberships.append(part[["clip", "index", "group", "label", "fold"]].rename(columns={"fold": "clip_fold"}).assign(fold=fold))
        checkpoint = args.output / f"head_C0p1_fold{fold}.npz"
        np.savez(checkpoint, coef=head.coef_, intercept=head.intercept_, classes=head.classes_,
                 C=np.array(.1), tol=np.array(1e-8), max_iter=np.array(5000), n_iter=head.n_iter_)
        # Check serialization and the class-1 margin convention used by the trainer.
        with np.load(checkpoint, allow_pickle=False) as saved:
            restored = (x @ saved["coef"].T + saved["intercept"]).reshape(-1, 2)
        np.testing.assert_allclose(restored, margin, rtol=0, atol=1e-12)
        heads.append({"fold": fold, "training_clips": len(part), "training_feature_rows": len(x),
                      "C": .1, "tol": 1e-8, "max_iter": 5000, "iterations": int(head.n_iter_[0]),
                      "head_path": str(checkpoint.resolve()), "head_sha256": sha(checkpoint)})
        print(json.dumps(heads[-1]), flush=True)
    table = pd.concat(outputs, ignore_index=True)
    assert not table.duplicated(["fold", "clip"]).any()
    assert (table["clip_fold"].ge(0) & table["clip_fold"].ne(table["fold"])).all()
    target_path = args.output / "teacher_C0p1_training_logits.csv.gz"
    table.to_csv(target_path, index=False)
    # The CLI reads a CSV then selects each fold and training clip IDs in manifest order.
    reread = pd.read_csv(target_path)
    for fold in range(4):
        train = dev.loc[dev["fold"].ne(fold)]
        selected = reread.loc[reread["fold"].eq(fold)].set_index("clip", verify_integrity=True).loc[train["clip"]]
        assert np.array_equal(selected["clip_fold"].to_numpy(), train["fold"].to_numpy())
        assert np.array_equal(selected["label"].to_numpy(), train["label"].to_numpy())
    membership = pd.concat(memberships, ignore_index=True)
    membership.to_csv(args.output / "training_membership.csv", index=False)
    pd.DataFrame(heads).to_csv(args.output / "heads.csv", index=False)
    provenance = {
        "prescription": "LogisticRegression(C=.1,tol=1e-8,max_iter=5000), default lbfgs L2 binary head",
        "feature_input": "Existing frozen R3D-18 512-D raw/flip features; no centering/standardization/input matching",
        "training_scope": "For each fold: dataset=rlvs_full, clip_fold>=0, clip_fold!=fold; both views, repeated label",
        "prediction_scope": "Training clips only; raw and flip signed class-1 decision margins",
        "teacher_logit_conversion": "Trainer constructs [-margin/2,+margin/2] for two classes",
        "validation_fitting_or_calibration": False,
        "heldout_or_external_features_used": False,
        "student_training_performed": False,
        "source_feature_sha256": sha(features_path), "source_manifest_sha256": sha(manifest_path),
        "membership_sha256": hashlib.sha256(membership.to_csv(index=False).encode()).hexdigest(),
        "targets_path": str(target_path.resolve()), "targets_sha256": sha(target_path),
        "script_sha256": sha(Path(__file__)), "rows": len(table),
        "sklearn": sklearn.__version__, "numpy": np.__version__, "blas_threads": args.threads,
        "source_feature_dtype": str(features.dtype), "heads": heads,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"targets": str(target_path.resolve()), "rows": len(table), "status": "ready"}), flush=True)


if __name__ == "__main__":
    main()
