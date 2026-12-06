# Delivery verification of the 24 selected student checkpoints

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

**All 24 `best.pt` files reproduce their already-selected validation probabilities.** Across **5,544 clip–model comparisons**, the maximum absolute probability difference is **1.1102230246251565 × 10⁻¹⁶**, with **zero argmax differences**.

This verifies checkpoint/prediction correspondence. It does not retrain, select epochs, tune parameters, reevaluate the locked set, or claim a new improvement in model quality.

## What was checked

The audit covers every completed run in `weight_grid` (16 models) and `intervention_grid` (8 models).

- Each `best.pt` strictly loads into the repository's canonical `Model(8)`, with **19,258 parameters** and the same **20 state-dict keys**. No missing or unexpected keys are accepted.
- The canonical source hash matches the source hash recorded in every training configuration.
- Each validation input tensor's content hash matches the corresponding training configuration. Only its development fold's raw validation frames are loaded from the reconstructed cache.
- The model runs in CPU float32 inference mode, with two threads and float64 final softmax. **No BN refresh is performed**: `best.pt` already contains the BN buffers used for its saved selected prediction.
- The comparison epoch comes directly from the existing `done.json::selected_epoch`. The audit does not recompute an optimum.
- Probabilities are compared clip by clip with the matching epoch in `validation_predictions.csv.gz`, after checking clip identity, group, label, fold, and seed.
- The model state-dict hash is unchanged by inference. No inference hook, wrapper, or extra projection is attached.

## Feature-distilled deployment models

All **four** centered-feature models pass the same strict canonical load and prediction comparison. Their separate `best_projection.pt` files exist and are hashed for provenance, but are **not loaded or used for inference**. Removing the training-only projection from deployment is therefore verified for the saved results, rather than inferred from parameter counting alone.

The deployed model remains 19,258 parameters in every condition. No feature projector is an inference dependency.

## Numeric interpretation

The probability discrepancy is at float64 decimal-serialization/roundoff scale. Every run is well within the recorded absolute probability tolerance of `1e-6`; this is an engineering comparison, not a statistical equivalence test. All decisions are identical.

The supplementary raw-logit difference column compares float32-derived values with CSV numbers parsed as float64. The logit columns were serialized from float32 arrays, while the saved probability column was computed in float64. Their decimal storage precision differs; the probability column is the direct quantity being verified here.

## Files

- `audit_best_checkpoints.py`: complete reproducible verification script.
- `checkpoint_verification.csv`: one row per model, strict-load/parameter checks, input-hash check, selected epoch, probability/logit differences, and decision differences.
- `per_clip_verification.csv.gz`: the 5,544 clip–model comparisons, with saved and replayed probabilities.
- `source_artifact_hashes.csv`: hashes of each delivered best checkpoint and its predictions/configuration/metadata; separate feature-projector hashes where applicable.
- `provenance.json`: aggregate outcome, input/model/source hashes, execution precision, scope, and the unchanged-source declaration.

## Publication scope

The audit needs `best.pt`, `config.json`, `done.json`, and the seven-epoch prediction CSV for each run. **It does not require publishing all seven intermediate checkpoint files.** Publishing `best.pt` plus the raw epoch-30 checkpoint and all seven prediction points is compatible with this verification. A separate feature projector can be retained as a training artifact without changing deployment.

This audit verifies `best.pt` only. The separately retained raw epoch-30 checkpoint has its original training BN buffers; reproducing its recorded BN-refreshed epoch-30 prediction requires the original train-only recalibration procedure. It should not be described as already equivalent to `best.pt` or as separately verified here.

No run checkpoint, prediction CSV, configuration, original model code, or active training script was modified by the audit.

## Reproduce

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/checkpoint_delivery_audit/audit_best_checkpoints.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --pixels /workspace/scratch/780f9680c736/cloud_audit/data/rlvs_development_rgb.npy \
  --runs-root /workspace/scratch/780f9680c736/cloud_audit \
  --output /workspace/scratch/780f9680c736/cloud_audit/checkpoint_delivery_audit \
  --threads 2
```

`--runs-root` should contain the `weight_grid` and `intervention_grid` directories. Paths may be relocated for publication; the recorded content hashes identify the audited files.
