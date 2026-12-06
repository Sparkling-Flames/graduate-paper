"""Construct a training-only positive-scale control for the archived C=1 teacher.

For each outer fold, a = mean_train_raw_flip(abs(m_C01)) /
mean_train_raw_flip(abs(m_C1)); the control uses a*m_C1 for both views.
No head is refitted and no validation/held-out margin enters the coefficient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from scipy.stats import spearmanr


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_teacher(path, members):
    """Select by the frozen training identity before examining labels/margins."""
    table = pd.read_csv(path)
    keys = ["clip", "clip_fold", "fold"]
    expected = members.set_index(keys)
    selected = table.set_index(keys, verify_integrity=True).loc[expected.index].copy()
    assert len(selected) == 2772 and selected.index.is_unique
    np.testing.assert_array_equal(selected.label.to_numpy(), expected.label.to_numpy())
    if "group" in selected:
        np.testing.assert_array_equal(selected.group.to_numpy(), expected.group.to_numpy())
    values = selected[["raw", "flip"]].to_numpy(dtype=np.float64)
    assert np.isfinite(values).all()
    return selected, len(table) - len(selected)


def order_check(original, scaled):
    """Check actual stored order, also after the trainer's float32 conversion."""
    records = {}
    for name, dtype in [("float64", np.float64), ("float32", np.float32)]:
        before, after = original.astype(dtype), scaled.astype(dtype)
        # Rounding can merge/split ties. Sort ties by the transformed value, then
        # check only genuinely ordered pairs; a tie split is not an order reversal.
        sort = np.lexsort((after, before))
        differences = np.diff(after[sort])
        ordered_before = np.diff(before[sort]) > 0
        reversals = int(((differences < 0) & ordered_before).sum())
        sign_changes = int(np.count_nonzero((before > 0) != (after > 0)))
        assert reversals == 0 and sign_changes == 0
        records.update({f"{name}_adjacent_order_reversals": reversals,
                        f"{name}_sign_changes": sign_changes,
                        f"{name}_unique_before": len(np.unique(before)),
                        f"{name}_unique_after": len(np.unique(after)),
                        f"{name}_spearman": float(spearmanr(before, after).statistic)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--temperature", type=float, default=2.)
    args = parser.parse_args()
    assert args.temperature == 2., "The registered comparison fixes T=2"
    repo = args.repo.resolve()
    pilot = repo / "experiments/video_kd_pilot"
    cloud = pilot / "cloud_followup_20261206"
    source_paths = {
        "manifest": pilot / "grouped_v2/manifest.csv",
        "C1": pilot / "pretrained_teacher/teacher_logits.csv.gz",
        "C01": cloud / "head_targets/teacher_C0p1_training_logits.csv.gz",
        "reference_scale": cloud / "independent_review/score_scale_by_fold.csv",
    }
    source_hashes = {key: sha(path) for key, path in source_paths.items()}
    manifest = pd.read_csv(source_paths["manifest"])
    dev = manifest.loc[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)].copy()
    assert len(dev) == 924 and dev.group.nunique() == 80
    assert dev["clip"].is_unique and dev["index"].is_unique
    assert set(dev.fold) == {0, 1, 2, 3} and dev.groupby("group").fold.nunique().eq(1).all()
    members = pd.concat([
        dev.loc[dev.fold.ne(fold), ["clip", "index", "fold", "group", "label"]]
           .rename(columns={"fold": "clip_fold"}).assign(fold=fold)
        for fold in range(4)
    ], ignore_index=True)
    assert len(members) == 2772
    assert (members.clip_fold.ge(0) & members.clip_fold.ne(members.fold)).all()
    c1, excluded_c1 = selected_teacher(source_paths["C1"], members)
    c01, excluded_c01 = selected_teacher(source_paths["C01"], members)
    # Match the local review's exact mean prescription: mean over two views per
    # clip, then mean over training clips within the outer fold.
    mean_c1 = c1[["raw", "flip"]].abs().mean(axis=1).groupby(level="fold").mean()
    mean_c01 = c01[["raw", "flip"]].abs().mean(axis=1).groupby(level="fold").mean()
    scales = mean_c01 / mean_c1
    assert (scales > 0).all() and np.isfinite(scales).all()
    reference = pd.read_csv(source_paths["reference_scale"])[["fold", "scale"]].drop_duplicates()
    assert len(reference) == 4 and reference.fold.is_unique
    reference = reference.set_index("fold").scale.sort_index()
    np.testing.assert_allclose(scales.sort_index(), reference, rtol=0, atol=1e-12)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target_rows, pair_rows, summaries, rank_rows = [], [], [], []
    for fold in range(4):
        part = members.loc[members.fold.eq(fold)].copy()
        # Both selected source tables have the same identity and order as members.
        original = c1.xs(fold, level="fold")[["raw", "flip"]].to_numpy(dtype=np.float64)
        regularized = c01.xs(fold, level="fold")[["raw", "flip"]].to_numpy(dtype=np.float64)
        scale = float(scales.loc[fold])
        scaled = original * scale
        np.testing.assert_allclose(np.abs(scaled).mean(), np.abs(regularized).mean(), rtol=0, atol=1e-12)
        assert len(original) == len(part)
        targets = part[["fold", "clip", "clip_fold", "label", "group"]].copy()
        targets["raw"], targets["flip"] = scaled[:, 0], scaled[:, 1]
        target_rows.append(targets)

        keys = part[["fold", "clip", "index", "clip_fold", "group", "label"]].loc[part.index.repeat(2)].reset_index(drop=True)
        keys["view"] = np.tile(["raw", "flip"], len(part))
        keys["scale"] = scale
        keys["margin_C1"] = original.reshape(-1)
        keys["margin_scaled_C1"] = scaled.reshape(-1)
        keys["margin_C01"] = regularized.reshape(-1)
        keys["residual_C01_minus_scaled"] = (regularized - scaled).reshape(-1)
        for name in ["C1", "scaled_C1", "C01"]:
            q = expit(keys[f"margin_{name}"].to_numpy() / args.temperature)
            keys[f"q_{name}_T2"] = q
            keys[f"entropy_{name}_T2"] = -xlogy(q, q) - xlogy(1-q, 1-q)
        pair_rows.append(keys)
        for view in ["both", "raw", "flip"]:
            by_view = keys if view == "both" else keys.loc[keys.view.eq(view)]
            for label in [-1, 0, 1]:
                subset = by_view if label == -1 else by_view.loc[by_view.label.eq(label)]
                check = order_check(subset.margin_C1.to_numpy(), subset.margin_scaled_C1.to_numpy())
                rank_rows.append(dict(fold=fold, view=view, label=label, views=len(subset), **check))
        labels = np.repeat(part.label.to_numpy(), 2)
        summaries.append(dict(
            fold=fold, training_clips=len(part), training_views=original.size, scale=scale,
            reference_scale=float(reference.loc[fold]), absolute_reference_difference=abs(scale-reference.loc[fold]),
            mean_abs_C1=float(np.abs(original).mean()), mean_abs_C01=float(np.abs(regularized).mean()),
            mean_abs_scaled_C1=float(np.abs(scaled).mean()),
            mean_abs_residual_C01_minus_scaled=float(np.abs(regularized-scaled).mean()),
            mean_signed_residual_C01_minus_scaled=float((regularized-scaled).mean()),
            teacher_C1_errors=int(np.count_nonzero((original.reshape(-1)>0)!=labels)),
            teacher_scaled_C1_errors=int(np.count_nonzero((scaled.reshape(-1)>0)!=labels)),
            teacher_C01_errors=int(np.count_nonzero((regularized.reshape(-1)>0)!=labels)),
            C01_vs_scaled_sign_differences=int(np.count_nonzero((regularized>0)!=(scaled>0))),
            mean_abs_T2_probability_residual=float(np.abs(keys.q_C01_T2-keys.q_scaled_C1_T2).mean()),
            spearman_C01_vs_scaled_both_views=float(spearmanr(regularized.reshape(-1), scaled.reshape(-1)).statistic),
            scaled_mean_confidence_T2=float(np.maximum(keys.q_scaled_C1_T2,1-keys.q_scaled_C1_T2).mean()),
            C01_mean_confidence_T2=float(np.maximum(keys.q_C01_T2,1-keys.q_C01_T2).mean()),
            scaled_mean_entropy_T2=float(keys.entropy_scaled_C1_T2.mean()),
            C01_mean_entropy_T2=float(keys.entropy_C01_T2.mean()),
        ))

    target = pd.concat(target_rows, ignore_index=True)
    target_file = output / "scaled_C1_training_logits.csv.gz"
    target.to_csv(target_file, index=False, compression={"method": "gzip", "mtime": 0})
    # Verify the serialized table through the same identity/order selection used
    # by the fixed student's loader. No special loader or loss is introduced.
    restored, excluded = selected_teacher(target_file, members)
    assert excluded == 0
    np.testing.assert_allclose(restored[["raw", "flip"]].to_numpy(), target[["raw", "flip"]].to_numpy(), rtol=0, atol=1e-12)
    members.to_csv(output / "training_membership.csv", index=False)
    pd.concat(pair_rows, ignore_index=True).to_csv(output / "training_target_pairs.csv.gz", index=False,
                                                compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(summaries).to_csv(output / "scales.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(output / "rank_and_sign_checks.csv", index=False)
    assert {key: sha(path) for key, path in source_paths.items()} == source_hashes
    provenance = dict(
        formula="a_f = mean_outer_train_raw_flip(abs(C01 margin)) / mean_outer_train_raw_flip(abs(C1 margin))",
        construction="Use a_f*C1 margin for both raw and flip views; one strictly positive coefficient per outer fold",
        teacher_logits_in_trainer="[-margin/2,+margin/2], detached; T=2 and convex lambda=.5 unchanged",
        development_clips=924, material_groups=80, training_clip_fold_instances=len(target), training_view_instances=2*len(target),
        sources={key: str(path) for key, path in source_paths.items()}, source_sha256=source_hashes,
        source_rows_excluded_by_training_identity={"C1": excluded_c1, "C01": excluded_c01},
        source_files_unchanged=True, heads_refitted=False, validation_or_heldout_used_in_coefficients=False,
        coefficient_uses_labels=False, classwise_or_viewwise_coefficients=False,
        temperature=args.temperature, target_file=str(target_file), target_sha256=sha(target_file),
        script_sha256=sha(Path(__file__)),
        constraints="Matches mean absolute training margin only; does not match entropy, each class mean, variance, every sample probability, or actual student gradients",
        interpretation="Training intervention. Distinct from multiplying an already-trained student's output; scaled vs real C01 tests all remaining target differences, not rank alone.",
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(pd.DataFrame(summaries)[["fold", "training_clips", "training_views", "scale", "mean_abs_scaled_C1", "mean_abs_C01", "C01_vs_scaled_sign_differences"]].to_string(index=False))
    print(json.dumps(dict(targets=str(target_file), rows=len(target), views=2*len(target), status="ready")))


if __name__ == "__main__":
    main()
