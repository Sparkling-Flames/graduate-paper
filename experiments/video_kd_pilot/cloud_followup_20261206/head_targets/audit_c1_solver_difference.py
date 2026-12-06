"""Train-only audit: tighter-tolerance C=1 versus archived C=1, with C=.1 scale reference."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    pilot = args.repo.resolve() / "experiments/video_kd_pilot"
    manifest = pd.read_csv(pilot / "grouped_v2/manifest.csv")
    dev = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    assert len(dev) == 924 and dev["clip"].is_unique
    with np.load(pilot / "pretrained_teacher/features.npz", allow_pickle=False) as cache:
        ids = pd.Index(cache["clips"])
        indexer = ids.get_indexer(dev["clip"])
        assert (indexer >= 0).all()
        features = cache["x"][indexer]
    archived = pd.read_csv(pilot / "pretrained_teacher/teacher_logits.csv.gz")
    c01_targets_path = args.output / "teacher_C0p1_training_logits.csv.gz"
    c01_hash_before = hashlib.sha256(c01_targets_path.read_bytes()).hexdigest()
    c01 = pd.read_csv(c01_targets_path)
    summary, details, fitting = [], [], []
    for fold in range(4):
        mask = dev["fold"].ne(fold).to_numpy()
        train = dev.loc[mask]
        assert (train["fold"].ge(0) & train["fold"].ne(fold)).all()
        x = features[mask].reshape(-1, 512)
        labels = np.repeat(train["label"].to_numpy(), 2)
        old_rows = archived.loc[archived["fold"].eq(fold)].set_index("clip", verify_integrity=True).loc[train["clip"]]
        c01_rows = c01.loc[c01["fold"].eq(fold)].set_index("clip", verify_integrity=True).loc[train["clip"]]
        for rows in (old_rows, c01_rows):
            assert np.array_equal(rows["clip_fold"].to_numpy(), train["fold"].to_numpy())
            assert np.array_equal(rows["label"].to_numpy(), train["label"].to_numpy())
        old = old_rows[["raw", "flip"]].to_numpy()
        new_c01 = c01_rows[["raw", "flip"]].to_numpy()
        with threadpool_limits(limits=args.threads), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(C=1., solver="lbfgs", tol=1e-8, max_iter=5000).fit(x, labels)
        if any(issubclass(item.category, ConvergenceWarning) for item in caught) or model.n_iter_.max() >= 5000:
            raise RuntimeError(f"C1 tight fit did not converge in fold {fold}")
        tight = model.decision_function(x).reshape(-1, 2)
        fitting.append({"fold": fold, "iterations": int(model.n_iter_[0])})
        for name, baseline, candidate in (
            ("C1tight_minus_C1archived", old, tight),
            ("C01tight_minus_C1tight", tight, new_c01),
        ):
            delta = candidate - baseline
            probability_delta = expit(candidate / 2) - expit(baseline / 2)
            changed = (candidate > 0) != (baseline > 0)
            summary.append({"fold": fold, "comparison": name, "training_clips": len(train),
                "training_views": delta.size, "margin_mean_absolute_difference": float(np.abs(delta).mean()),
                "margin_max_absolute_difference": float(np.abs(delta).max()),
                "margin_raw_mean_absolute_difference": float(np.abs(delta[:, 0]).mean()),
                "margin_raw_max_absolute_difference": float(np.abs(delta[:, 0]).max()),
                "probability_T2_mean_absolute_difference": float(np.abs(probability_delta).mean()),
                "probability_T2_max_absolute_difference": float(np.abs(probability_delta).max()),
                "prediction_changed_views": int(changed.sum()),
                "prediction_changed_clips_any_view": int(changed.any(axis=1).sum()),
                "prediction_changed_raw_views": int(changed[:, 0].sum())})
            details.append(pd.DataFrame({"fold": fold, "comparison": name,
                "clip": np.repeat(train["clip"].to_numpy(), 2),
                "clip_fold": np.repeat(train["fold"].to_numpy(), 2),
                "label": labels, "view": np.tile(["raw", "flip"], len(train)),
                "baseline_margin": baseline.ravel(), "candidate_margin": candidate.ravel(),
                "margin_difference": delta.ravel(),
                "probability_T2_difference": probability_delta.ravel(),
                "prediction_changed": changed.ravel()}))
    table = pd.DataFrame(summary)
    table.to_csv(args.output / "c1_solver_comparison.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(args.output / "c1_solver_margin_differences.csv.gz", index=False)
    sizes = table.pivot(index="fold", columns="comparison", values=[
        "margin_mean_absolute_difference", "probability_T2_mean_absolute_difference"])
    scales = pd.DataFrame({"fold": sizes.index,
        "solver_to_C_effect_margin_mean_absolute_ratio": (
            sizes["margin_mean_absolute_difference"]["C1tight_minus_C1archived"] /
            sizes["margin_mean_absolute_difference"]["C01tight_minus_C1tight"]).to_numpy(),
        "solver_to_C_effect_T2_probability_mean_absolute_ratio": (
            sizes["probability_T2_mean_absolute_difference"]["C1tight_minus_C1archived"] /
            sizes["probability_T2_mean_absolute_difference"]["C01tight_minus_C1tight"]).to_numpy()})
    scales.to_csv(args.output / "c1_solver_effect_scale.csv", index=False)
    assert hashlib.sha256(c01_targets_path.read_bytes()).hexdigest() == c01_hash_before
    source_diagnose = pilot / "pretrained_teacher/head_diagnostics/diagnose.py"
    meta = {
        "scope": "Per-fold outer-training clips and both views only; no validation scoring/calibration",
        "C1_tight_prescription": "LogisticRegression(C=1.,solver=lbfgs,tol=1e-8,max_iter=5000)",
        "archive_prescription": "teacher.py: LogisticRegression(C=1,max_iter=2000), original solver defaults",
        "main_head_diagnostics_prescription": "diagnose.py::fit_head explicitly uses solver=lbfgs,max_iter=5000,tol=1e-8 for every C including .1",
        "main_head_diagnostics_sha256": hashlib.sha256(source_diagnose.read_bytes()).hexdigest(),
        "replication_claim": "Same head fitting prescription as main head_diagnostics; no assertion of bitwise identity across sklearn/BLAS versions",
        "limitation": "Tight C1 versus archive includes numerical environment/reproducibility differences, not exclusively the tolerance parameter",
        "sklearn": sklearn.__version__, "numpy": np.__version__, "threads": args.threads,
        "fits": fitting, "existing_C01_target_sha256_unchanged": c01_hash_before,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "student_training_performed": False,
    }
    (args.output / "c1_solver_audit_provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(table.to_string(index=False))
    print(scales.to_string(index=False))


if __name__ == "__main__":
    main()
