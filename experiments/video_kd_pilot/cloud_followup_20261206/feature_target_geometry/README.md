# Training-only teacher feature geometry

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

## Decision supported by this diagnostic

For one limited feature-distillation experiment, use the **teacher feature minus its own fold's training mean**, followed by the existing cosine loss and training-only `Linear(32,512)`. Use the preset objective **CE + 1.0 × feature loss**, with logit loss off, while retaining the fixed 19,258-parameter inference student and the registered training/evaluation settings.

This is an exploratory prescription based on training-target geometry and initial gradient scale. It is not an observed accuracy improvement, a proof that centering is necessary, or a coefficient selected from validation scores. No validation performance was read for this diagnostic. No running trainer code was modified.

Plain cosine contains useful clip-specific variation, but it also gives substantial credit to a common direction. Subtracting the training mean removes that easy common component. The gradient probe indicates that beta 0.1 produces a weak auxiliary gradient at initialization; beta 1 keeps the feature gradient below CE in all eight examined batches while making it large enough to constitute a meaningful intervention.

## 1. Common direction and rank

Each fold uses only its training clips, taking the existing raw and horizontal-flip teacher views with equal weight. Features are the repository's cached 512-dimensional frozen R3D-18 vectors. Folds share some training clips, and the two views of a clip are correlated; the following are descriptive measurements, not independent-sample significance tests.

| Held development fold | Training clips | Mean cosine to training mean direction | Constant-mean-direction cosine loss | Centered PCA: variance in first 32 dimensions | Class-centered pooled PCA: variance in first 32 |
|---|---:|---:|---:|---:|---:|
| 0 | 704 | 0.7550 | 0.2450 | 63.88% | 62.23% |
| 1 | 705 | 0.7542 | 0.2458 | 62.40% | 60.86% |
| 2 | 698 | 0.7568 | 0.2432 | 62.83% | 61.14% |
| 3 | 665 | 0.7590 | 0.2410 | 60.60% | 59.36% |

The mean feature contributes **54.7–56.4% of the uncentered squared feature energy**. Within each fold, the cosine between the violence and nonviolence class mean vectors is **0.927–0.942**. A common positive direction is therefore a substantial part of the target geometry, rather than a class-specific signal by itself.

This common-direction shortcut is compatible even with the bias-free projection. The student pooled feature follows a ReLU and is nonnegative. Setting every projection column to the same vector yields that vector times the sum of the student coordinates; whenever the sum is positive, its direction is identical for all clips. The projection can therefore improve plain cosine loss by learning the common teacher direction without preserving differences between clips.

For unit target vectors \(u_i\), the best possible constant unit direction has average cosine

\[
\max_{\|v\|=1}\frac{1}{N}\sum_i v^\top u_i
=\left\|\frac{1}{N}\sum_i u_i\right\|.
\]

This quantity is **0.755–0.759** for the original targets and only **0.028–0.051** after subtracting each fold's training mean and then normalizing. The corresponding best constant-direction loss changes from approximately **0.24** to **0.95–0.97**. Centering therefore removes most of the loss reduction available from a shared direction.

Centering does not make these targets almost zero: the minimum centered feature norm across these training observations is **8.50**. The mean raw-versus-flip cosine remains **0.926–0.928**, compared with **0.969** before centering. These checks reduce two immediate concerns—near-zero normalization and loss of most flip consistency—but do not establish that every remaining direction is relevant to violence classification.

The PCA result is a warning against describing `32 -> 512` as recovery of all teacher information. An optimal rank-32 linear representation of the centered teacher vectors preserves only about 61–64% of their squared variation here. PCA variance is not the cosine objective, and it is not class-discriminative information: the unpreserved variation may include nuisances. These numbers do not prove that a 32-dimensional student cannot classify the binary task.

The class-centered PCA is diagnostic only. **Do not subtract a separate class mean when constructing training targets.** That would remove the between-class mean component and would introduce a label-conditioned target transformation. The proposed target uses one mean across all training clips and both views in that fold.

## 2. Initial gradient scale on real training batches

The probe uses seed `20261121`, the exact canonical `Model(8)`, and the extension's existing projection initialization. For each fold it constructs the same epoch-1 permutation and flip stream as the trainer, then evaluates the first two real 32-clip batches. It performs **zero optimizer steps**. Student weights are checked to remain unchanged. Batch-normalization uses training-batch statistics; its running buffers can update across the two probes.

CE and feature gradients are computed from the same forward pass. Feature loss has no gradient through the binary classification head, so both whole-student and backbone-only ratios are reported.

| Target | Unweighted feature/CE gradient ratio: full student, mean [min, max] | Backbone ratio, mean [min, max] | Mean cosine between CE and feature backbone gradients |
|---|---:|---:|---:|
| Original feature | 0.237 [0.152, 0.295] | 0.287 [0.170, 0.370] | 0.118 |
| Training-mean-centered feature | 0.238 [0.158, 0.332] | 0.287 [0.177, 0.350] | 0.034 |

For centered targets:

- **beta 0.1:** the feature-gradient norm is about **2.4%** of CE across all student parameters, or **2.9%** within the backbone on average. This is weak; the probe does not justify calling it exactly ineffective.
- **beta 1.0:** the corresponding averages are **23.8%** and **28.7%**. The feature norm is still lower than CE in every examined batch. This is the preset used for the proposed single exploration.

The raw and centered targets have almost the same student-gradient scale. The centering decision is based on removal of the common direction, not on artificially enlarging the gradient. The mean projection-gradient norm is 0.317 for plain targets versus 0.082 for centered targets; this is consistent with a strong common alignment signal acting on the projection in the plain version, but a two-batch initialization probe cannot establish what the trained system will do.

These ratios need not hold later in training. CE can shrink, the projection can change, and gradient directions can conflict. The probe supplies an initial-scale sanity check, not an optimizer guarantee, an optimal beta, or a generalization result. Do not choose among beta values after seeing this feature experiment's validation scores and then present the selected value as independently confirmed.

## 3. Target construction for the proposed experiment

For each fold independently, compute

\[
\mu_{\mathrm{train}}=\frac{1}{2N_{\mathrm{train}}}
\sum_{i\in\mathrm{train}}\left(h_{i,\mathrm{raw}}+h_{i,\mathrm{flip}}\right),
\qquad
\tilde h_{i,v}=h_{i,v}-\mu_{\mathrm{train}}.
\]

Use `--lambda-kd 0 --feature-weight 1` with that fold's centered cache supplied through `--teacher-features`. This gives CE weight 1, logit weight 0, and feature weight 1. The cosine function normalizes internally. No input matching, teacher-head change, feature whitening, class centering, extra nonlinear projection, or combined KD search is included.

`training_fold_means.npz` stores the four exact float64 means. Means use training rows only; held development and locked-test rows never enter them. A centered cache for one fold must contain the teacher targets for that fold's training clip IDs, not targets centered using a mean fitted across all 924 development clips.

The prepared caches are `targets/centered_targets_fold0.npz` through `targets/centered_targets_fold3.npz`. Each contains `clips`, `x`, `training_mean`, and `fold`. The `x` array is float32 with shape `(N_train, 2, 512)`; no validation or locked-test rows are present. `targets/centered_target_caches.csv` records content hashes and source provenance, and `targets/training_membership.csv` records the member IDs. After the float32 cast, the largest absolute residual feature-coordinate mean is below `1.8e-8` in each fold.

## Files and reproduction

- `diagnose_geometry.py`: exact float64 target-direction and PCA calculations, with BLAS thread limiting.
- `fold_summary.csv`: fold-level cosine quantiles, energy decomposition, norm summaries, flip consistency, and PCA summaries.
- `training_feature_geometry.csv.gz`: per-training-clip/view feature norms and cosine to that fold's training mean direction.
- `centered_pca_spectrum.csv`: all 512 exact eigenvalue ratios for each fold and centering scope.
- `training_membership.csv`: analyzed training clip IDs, groups, labels, and original fold membership.
- `training_fold_means.npz`: fold-specific means used by the diagnostics.
- `provenance.json`: source hashes, membership hash, mathematical definitions, precision, and scope.
- `probe_initial_gradients.py`: real-training-batch gradient-scale diagnostic.
- `initial_gradient_probe.csv`: all 16 rows: 4 folds × 2 batches × 2 target variants.
- `initial_gradient_summary.csv`: aggregate gradient-scale summaries by target variant.
- `gradient_probe_membership.csv`: exact clip IDs and flip choices used by the eight real batches.
- `gradient_probe_provenance.json`: seed, initialization hashes, implementation hash, and probe limits.
- `export_centered_targets.py`: prepares the four fold-specific training target caches for the unchanged trainer.
- `targets/`: prepared centered target NPZs, stored means, membership, and file hashes.

Recompute the geometry:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry/diagnose_geometry.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --output /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry \
  --threads 1
```

Recompute the gradient probe, once the real development-only pixel cache is complete:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry/probe_initial_gradients.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --pixels /workspace/scratch/780f9680c736/cloud_audit/data/rlvs_development_rgb.npy \
  --output /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry \
  --seed 20261121 --threads 1
```

Recreate the prepared target caches:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry/export_centered_targets.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --geometry /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry \
  --output /workspace/scratch/780f9680c736/cloud_audit/feature_target_geometry/targets
```

## Git归档范围

四份 `centered_targets_fold*.npz` 已实际用于训练；为避免重复保存可确定性派生的向量，Git仅保留均值、成员、哈希和导出脚本。用分步复现中的 `export_centered_targets.py --geometry ...` 可重建。
