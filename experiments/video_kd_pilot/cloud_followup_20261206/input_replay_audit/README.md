# Archived-checkpoint replay on reconstructed development pixels

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

## Finding

The reconstructed development cache and CPU replay produce predictions close to the archived GPU predictions for the eight checked checkpoints. Across 924 development clips per method, mean absolute probability differences are **0.000695 for CE** and **0.000741 for KD**, with maximum differences **0.009102** and **0.010736**. Each method changes one decision near probability 0.5; six of the eight method–fold macro-F1 values are unchanged.

This is a behavioral replay audit of the data and execution pipeline. It supports the absence of a large input-indexing or preprocessing mismatch in the checked path. **It does not prove byte-identical pixels.** The old pixel-cache hash is unavailable, and GPU bfloat16 versus CPU float32, arithmetic backend, and decoding-backend differences are jointly present and cannot be separated by this audit. New training comparisons must continue to use their paired CPU CE/KD controls rather than mixing old GPU scores with new CPU scores.

## Original evaluation protocol verified before replay

The source is `temperature_review/temperature.py` and its `development_predictions.csv.gz`, selecting:

```text
seed = 20261121
T = 2
rule = fixed30
epoch = 30
```

The source code explicitly applies `refresh_bn(network(..., "epoch_30.pt"), train_x)` before both the CE fixed30 and KD epoch-30 prediction. CE is stored in the source CSV's `ce` column; KD is stored in `p`. The original refresh implementation is `grouped_v2/stopping.py::refresh_bn`:

- Use only the corresponding outer fold's training clips and horizontal flips, in batches of 32.
- Recompute channel first and second moments layer by layer, keeping earlier BN layers fixed.
- Preserve the original float32 reductions followed by float64 moment accumulation.
- Predict on the held development fold's unaugmented raw clips.
- Convert float32 output logits to float64 before softmax, matching the archived calculation.

The replay imports the unchanged canonical `Model(8)` and the extension's CPU adaptation of the same refresh/prediction operations. It loads the original epoch-30 state dicts strictly. No optimizer is created, no checkpoint is selected, no old file is modified, and no locked-test or external set is evaluated.

The archived metadata identifies an **NVIDIA GeForce RTX 4060 Laptop GPU**, **PyTorch 2.7.1+cu126**, and **bf16=True**. The replay uses **PyTorch 2.7.1+cpu**, float32, and two CPU threads. Original checkpoints are:

```text
experiments/video_kd_pilot/epoch_threshold_review/fits/{fold}/ce_20261121/epoch_30.pt
experiments/video_kd_pilot/pretrained_teacher/fits/{fold}/kd_20261121/epoch_30.pt
```

## Per-fold numerical differences

Probability differences below are fractions in [0,1], not percentage points. F1 differences are percentage points.

| Fold | Method | Mean absolute probability difference | Maximum absolute probability difference | Changed decisions | Macro-F1 difference, percentage points |
|---|---|---:|---:|---:|---:|
| 0 | CE | 0.000785 | 0.005844 | 0 / 220 | 0 |
| 0 | KD T2, lambda .5 | 0.000840 | 0.007392 | 0 / 220 | 0 |
| 1 | CE | 0.000519 | 0.004122 | 0 / 219 | 0 |
| 1 | KD T2, lambda .5 | 0.000879 | 0.010736 | 1 / 219 | +0.4426 |
| 2 | CE | 0.000736 | 0.009102 | 1 / 226 | −0.7485 |
| 2 | KD T2, lambda .5 | 0.000768 | 0.005665 | 0 / 226 | 0 |
| 3 | CE | 0.000733 | 0.006904 | 0 / 259 | 0 |
| 3 | KD T2, lambda .5 | 0.000518 | 0.005155 | 0 / 259 | 0 |

For the changed CE decision, the archived probability lies only **0.000732** away from 0.5. For the changed KD decision, it lies **0.001587** away. A small numerical probability change can therefore alter one hard decision and move fold macro-F1. These are not new training improvements or regressions and are not used to re-rank methods.

The script's `review_alert` column is an engineering notification for visibly large discrepancies, not a statistical equivalence test. None of its alert thresholds fired. The substantive evidence is the actual per-clip difference distribution, decision changes, scope, and the limitations above.

## Audit artifacts

- `replay_archived_checkpoints.py`: complete reproducible replay script.
- `replay_summary.csv`: method/fold mean, max, p95, p99 and signed probability differences; changed decisions; original/replayed macro-F1 and difference.
- `per_clip_differences.csv.gz`: each evaluated clip's ID, group, label, original index, probabilities, predictions, and CPU logits.
- `method_numeric_summary.csv`: pooled probability differences and decision-change counts within each method, without comparing their performance.
- `replay_membership.csv`: exact BN-training and development-validation memberships for each fold.
- `checkpoint_sources.csv`: original checkpoint paths/hashes and archived execution metadata.
- `provenance.json`: verified source-code hashes, archived prediction hash, reconstructed pixel-cache hash, execution precision, and scope limits.

Reproduce:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/input_replay_audit/replay_archived_checkpoints.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --pixels /workspace/scratch/780f9680c736/cloud_audit/data/rlvs_development_rgb.npy \
  --output /workspace/scratch/780f9680c736/cloud_audit/input_replay_audit \
  --threads 2
```
