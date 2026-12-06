"""Verify delivered best.pt files against their already-selected per-clip predictions.

Canonical Model(8), strict load, raw validation inputs, no projection, no BN refresh,
no optimizer, no epoch reselection. Does not require every intermediate checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_extension"))
from fixed_student_kd import reference_module, predict, _tensor_hash, _state_hash


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    repo = args.repo.resolve()
    reference = reference_module(repo)
    canonical_path = repo / "experiments/video_kd_pilot/train.py"
    canonical_hash = sha(canonical_path)
    manifest_path = repo / "experiments/video_kd_pilot/grouped_v2/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    development = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    assert len(development) == 924 and development["clip"].is_unique
    pixels = np.load(args.pixels, mmap_mode="r", allow_pickle=False)
    assert pixels.shape == (2000, 8, 64, 64, 3) and pixels.dtype == np.uint8
    validation = {}
    for fold in range(4):
        rows = development.loc[development["fold"].eq(fold)].copy()
        assert rows["fold"].ge(0).all()
        frames = torch.from_numpy(pixels[rows["index"].to_numpy(dtype=np.int64)])
        assert frames.reshape(len(frames), -1).any(dim=1).all()
        validation[fold] = (rows, frames, _tensor_hash(frames))
    run_dirs = []
    for grid, expected in (("weight_grid", 16), ("intervention_grid", 8)):
        completed = sorted((args.runs_root / grid).glob("*/done.json"))
        if len(completed) != expected:
            raise ValueError(f"Expected {expected} completed runs in {grid}, found {len(completed)}")
        run_dirs.extend((grid, path.parent) for path in completed)
    args.output.mkdir(parents=True, exist_ok=True)
    records, details, source_hashes = [], [], []
    for grid, run in run_dirs:
        config_path, done_path = run / "config.json", run / "done.json"
        checkpoint_path, prediction_path = run / "best.pt", run / "validation_predictions.csv.gz"
        configuration = json.loads(config_path.read_text())
        done = json.loads(done_path.read_text())
        fold, epoch = int(configuration["provenance"]["fold"]), int(done["selected_epoch"])
        rows, frames, pixels_hash = validation[fold]
        assert configuration["canonical_train_sha256"] == canonical_hash
        assert configuration["inputs_sha256"]["val_x"] == pixels_hash
        assert done["parameters"] == 19258
        feature_run = configuration["config"]["feature_weight"] > 0
        all_predictions = pd.read_csv(prediction_path)
        # Metadata check only; no checkpoint is loaded or selected for these epochs.
        expected_epochs = set(configuration["config"]["selection_epochs"])
        assert set(all_predictions["epoch"]) == expected_epochs
        assert all_predictions.groupby("epoch").size().eq(len(rows)).all()
        chosen = all_predictions.loc[all_predictions["epoch"].eq(epoch)].set_index("clip", verify_integrity=True).loc[rows["clip"]]
        assert np.array_equal(chosen["label"].to_numpy(), rows["label"].to_numpy())
        assert np.array_equal(chosen["group"].to_numpy(), rows["group"].to_numpy())
        assert chosen["fold"].eq(fold).all() and chosen["seed"].eq(done["seed"]).all()

        # Construct only the canonical inference model: no wrapper, projection or hooks.
        model = reference.Model(8).to(device="cpu", memory_format=torch.channels_last_3d)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        assert parameters == 19258
        state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        assert set(state) == set(model.state_dict())
        incompatible = model.load_state_dict(state, strict=True)
        assert not incompatible.missing_keys and not incompatible.unexpected_keys
        assert not any(module._forward_pre_hooks or module._forward_hooks for module in model.modules())
        assert not any("projection" in name for name in model.state_dict())
        before = _state_hash(model.state_dict())
        logits = predict(model, frames)  # eval + inference_mode, no BN recalibration.
        assert _state_hash(model.state_dict()) == before
        probability = logits.double().softmax(1)[:, 1].numpy()
        saved_probability = chosen["p"].to_numpy()
        delta = probability - saved_probability
        changed = (probability > .5) != (saved_probability > .5)
        logit_difference = np.abs(logits.numpy() - chosen[["logit0", "logit1"]].to_numpy())
        record = {"grid": grid, "run": run.name, "fold": fold, "seed": done["seed"],
            "selected_epoch": epoch, "validation_clips": len(rows), "strict_load": True,
            "canonical_parameters": parameters, "canonical_state_keys": len(state),
            "canonical_source_matches_training": True, "validation_input_hash_matches_training": True,
            "feature_training": bool(feature_run), "projection_attached_for_inference": False,
            "separate_best_projection_exists": (run / "best_projection.pt").is_file(),
            "BN_refreshed_in_audit": False, "student_state_unchanged_by_inference": True,
            "mean_absolute_probability_difference": float(np.abs(delta).mean()),
            "max_absolute_probability_difference": float(np.abs(delta).max()),
            "max_absolute_logit_difference": float(logit_difference.max()),
            "argmax_difference_count": int(changed.sum()),
            "probabilities_equal_within_1e_6": bool(np.abs(delta).max() <= 1e-6),
            "best_pt_sha256": sha(checkpoint_path)}
        if feature_run:
            assert record["separate_best_projection_exists"]
        records.append(record)
        details.append(rows[["clip", "group", "label", "index"]].reset_index(drop=True).assign(
            grid=grid, run=run.name, fold=fold, seed=done["seed"], selected_epoch=epoch,
            saved_probability=saved_probability, best_checkpoint_probability=probability,
            probability_difference=delta, argmax_difference=changed))
        source_hashes.append({"grid": grid, "run": run.name, "best_pt_path": str(checkpoint_path.resolve()),
            "best_pt_sha256": record["best_pt_sha256"], "predictions_sha256": sha(prediction_path),
            "config_sha256": sha(config_path), "done_sha256": sha(done_path),
            "best_projection_sha256": sha(run / "best_projection.pt") if feature_run else None})
        pd.DataFrame(records).to_csv(args.output / "checkpoint_verification.csv", index=False)
        print(json.dumps(record), flush=True)
        del model
    table = pd.DataFrame(records)
    pd.concat(details, ignore_index=True).to_csv(args.output / "per_clip_verification.csv.gz", index=False)
    pd.DataFrame(source_hashes).to_csv(args.output / "source_artifact_hashes.csv", index=False)
    provenance = {
        "scope": "24 completed models: weight_grid16 + intervention_grid8; best.pt only",
        "models_checked": len(table), "clip_model_comparisons": int(table["validation_clips"].sum()),
        "strict_canonical_load_passed": bool(table["strict_load"].all()),
        "all_models_19258_parameters": bool(table["canonical_parameters"].eq(19258).all()),
        "feature_models_checked": int(table["feature_training"].sum()),
        "projection_used_for_inference": False, "BN_recalibration_performed": False,
        "all_student_state_dicts_unchanged_by_inference": bool(table["student_state_unchanged_by_inference"].all()),
        "max_absolute_probability_difference": float(table["max_absolute_probability_difference"].max()),
        "total_argmax_differences": int(table["argmax_difference_count"].sum()),
        "all_probabilities_equal_within_1e_6": bool(table["probabilities_equal_within_1e_6"].all()),
        "criterion_note": "1e-6 absolute probability tolerance is a float32 engineering comparison, not statistical equivalence",
        "comparison_epoch_source": "Existing done.json selected_epoch; no re-selection or tuning",
        "input_scope": "Only each model's raw development-validation frames, using manifest original indices",
        "pixel_hashes_match_training_configs": bool(table["validation_input_hash_matches_training"].all()),
        "publication_compatibility": "Requires best.pt, config.json, done.json and seven-epoch prediction CSV; does not require all intermediate epoch checkpoints. Separate projection may be archived for feature runs but is not an inference dependency.",
        "precision": "CPU float32 forward, float64 final softmax", "torch": str(torch.__version__), "threads": args.threads,
        "pixels_sha256": sha(args.pixels), "manifest_sha256": sha(manifest_path),
        "canonical_model_source_sha256": canonical_hash, "script_sha256": sha(Path(__file__)),
        "original_checkpoints_predictions_configs_unmodified": True,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
