"""Replay archived CE/KD epoch-30 checkpoints on reconstructed development pixels.

Same train-only raw+flip layerwise BN recalibration and raw validation predictions
as temperature_review. No training, checkpoint selection, or held-out evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_extension"))
from fixed_student_kd import load_development_data, predict, reference_module, refresh_bn


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def macro_f1(y, prediction):
    matrix = np.bincount(2 * y + prediction, minlength=4).reshape(2, 2)
    return float((2 * np.diag(matrix) / (matrix.sum(0) + matrix.sum(1)).clip(min=1)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    repo = args.repo.resolve()
    pilot = repo / "experiments/video_kd_pilot"
    reference = reference_module(repo)
    source_path = pilot / "temperature_review/development_predictions.csv.gz"
    archived = pd.read_csv(source_path)
    selected = archived.loc[archived["seed"].eq(20261121) & archived["T"].eq(2) & archived["rule"].eq("fixed30")].copy()
    assert len(selected) == 924 and selected["clip"].is_unique and selected["epoch"].eq(30).all()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, details, membership, checkpoints = [], [], [], []
    started = time.monotonic()
    for fold in range(4):
        train_rows, val_rows, arrays, _, _ = load_development_data(
            repo, args.pixels, fold, need_logits=False, need_features=False)
        train_x, train_y, val_x, val_y = arrays
        assert (train_rows["fold"].ge(0) & train_rows["fold"].ne(fold)).all()
        assert val_rows["fold"].eq(fold).all()
        source = selected.loc[selected["fold"].eq(fold)].set_index("clip", verify_integrity=True).loc[val_rows["clip"]]
        assert np.array_equal(source["label"].to_numpy(), val_rows["label"].to_numpy())
        assert np.array_equal(source["group"].to_numpy(), val_rows["group"].to_numpy())
        membership.extend([
            train_rows[["clip", "index", "group", "label", "fold"]].rename(columns={"fold": "clip_fold"}).assign(analysis_fold=fold, role="BN_training"),
            val_rows[["clip", "index", "group", "label", "fold"]].rename(columns={"fold": "clip_fold"}).assign(analysis_fold=fold, role="development_validation"),
        ])
        for method, directory, archived_column in (
            ("CE", pilot / f"epoch_threshold_review/fits/{fold}/ce_20261121", "ce"),
            ("KD_T2_lambda0p5", pilot / f"pretrained_teacher/fits/{fold}/kd_20261121", "p"),
        ):
            checkpoint = directory / "epoch_30.pt"
            metadata = json.loads((directory / "done.json").read_text())
            assert metadata["width"] == 8 and metadata["seed"] == 20261121
            model = reference.Model(8).to(device="cpu", memory_format=torch.channels_last_3d)
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
            checkpoint_started = time.monotonic()
            refresh_bn(model, train_x)
            logits = predict(model, val_x)
            probabilities = logits.double().softmax(1)[:, 1].numpy()
            old = source[archived_column].to_numpy()
            delta = probabilities - old
            old_decision = old > .5
            new_decision = logits.argmax(1).numpy()
            np.testing.assert_array_equal(new_decision, probabilities > .5)
            changed = old_decision != new_decision
            y = val_y.numpy()
            old_f1 = macro_f1(y, old_decision.astype(int))
            new_f1 = macro_f1(y, new_decision)
            record = {
                "fold": fold, "method": method, "seed": 20261121, "epoch": 30,
                "train_clips_for_BN": len(train_y), "validation_clips": len(val_y),
                "probability_mean_absolute_difference": float(np.abs(delta).mean()),
                "probability_max_absolute_difference": float(np.abs(delta).max()),
                "probability_p95_absolute_difference": float(np.quantile(np.abs(delta), .95)),
                "probability_p99_absolute_difference": float(np.quantile(np.abs(delta), .99)),
                "probability_mean_signed_difference": float(delta.mean()),
                "argmax_changed_clips": int(changed.sum()),
                "archived_macro_f1": old_f1, "replayed_macro_f1": new_f1,
                "macro_f1_difference": new_f1 - old_f1,
                "macro_f1_difference_percentage_points": 100 * (new_f1 - old_f1),
                "max_archived_distance_from_half_among_changed": float(np.abs(old[changed] - .5).max()) if changed.any() else 0.,
                "seconds": time.monotonic() - checkpoint_started,
            }
            # These are engineering alert thresholds, not statistical equivalence bounds.
            record["review_alert"] = bool(record["probability_mean_absolute_difference"] > .02 or
                record["probability_max_absolute_difference"] > .15 or
                record["argmax_changed_clips"] / len(y) > .02 or
                abs(record["macro_f1_difference_percentage_points"]) > 1.)
            summaries.append(record)
            details.append(val_rows[["clip", "group", "label", "index"]].reset_index(drop=True).assign(
                fold=fold, method=method, seed=20261121, epoch=30, archived_probability=old,
                replayed_probability=probabilities, probability_difference=delta,
                absolute_probability_difference=np.abs(delta), archived_prediction=old_decision.astype(int),
                replayed_prediction=new_decision, argmax_changed=changed,
                cpu_logit0=logits[:, 0].numpy(), cpu_logit1=logits[:, 1].numpy()))
            checkpoints.append({"fold": fold, "method": method, "path": str(checkpoint),
                "sha256": sha(checkpoint), "archived_prediction_column": archived_column,
                "original_gpu": metadata.get("gpu"), "original_bf16": metadata.get("bf16"),
                "original_torch": metadata.get("pytorch"), "original_cuda": metadata.get("cuda")})
            pd.DataFrame(summaries).to_csv(args.output / "replay_summary.csv", index=False)
            pd.concat(details, ignore_index=True).to_csv(args.output / "per_clip_differences.csv.gz", index=False)
            print(json.dumps(record), flush=True)
            del model
        del train_x, val_x, arrays
    pd.concat(membership, ignore_index=True).to_csv(args.output / "replay_membership.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(args.output / "checkpoint_sources.csv", index=False)
    prediction_table = pd.concat(details, ignore_index=True)
    aggregate = prediction_table.groupby("method").agg(
        clips=("clip", "size"), mean_absolute_probability_difference=("absolute_probability_difference", "mean"),
        maximum_absolute_probability_difference=("absolute_probability_difference", "max"),
        changed_decisions=("argmax_changed", "sum"))
    aggregate.to_csv(args.output / "method_numeric_summary.csv")
    checked_sources = [
        pilot / "temperature_review/temperature.py", pilot / "grouped_v2/stopping.py",
        pilot / "train.py", Path(__file__).resolve().parents[1] / "training_extension/fixed_student_kd.py",
    ]
    provenance = {
        "purpose": "Numerical replay audit of reconstructed development pixels and CPU execution, not reevaluation or selection of methods",
        "scope": "924 development clips; BN uses each fold's training raw+flip clips; prediction uses that fold's validation raw clips",
        "archived_selector": {"seed": 20261121, "T": 2, "rule": "fixed30", "epoch": 30},
        "archived_columns": {"CE": "ce", "KD_T2_lambda0p5": "p"},
        "original_protocol_verified": "temperature.py applies refresh_bn(network(epoch_30.pt),train_x) before CE/KD raw validation prediction",
        "BN_protocol": "B32; raw+horizontal flip; per-layer channel first/second moments; preceding BN frozen; original float32 sums cast to float64 accumulators",
        "current_execution": {"device": "CPU", "precision": "float32 inference; float64 final softmax and BN accumulators", "torch": str(torch.__version__), "threads": args.threads},
        "original_execution": "Archived metadata: RTX 4060 Laptop GPU, torch2.7.1+cu126, bf16=True",
        "limitations": "No old RGB-cache hash. GPU bfloat16 versus CPU float32, backend arithmetic and pixel-decoding backend differences are jointly present and cannot be separated by this replay. Close predictions do not prove byte-identical pixels.",
        "no_heldout_or_external_evaluation": True, "no_student_training_or_checkpoint_selection": True,
        "original_predictions_unchanged": True, "original_checkpoints_unchanged": True,
        "pixels_path": str(args.pixels.resolve()), "pixels_sha256": sha(args.pixels),
        "archived_predictions_sha256": sha(source_path),
        "source_code_sha256": {str(path): sha(path) for path in checked_sources},
        "script_sha256": sha(Path(__file__)),
        "review_alert_definition": "mean |p delta|>.02 or max>.15 or >2% changed decisions or |F1 delta|>1pp; engineering alert only, not equivalence criteria",
        "seconds": time.monotonic() - started,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(aggregate.to_string())


if __name__ == "__main__":
    main()
