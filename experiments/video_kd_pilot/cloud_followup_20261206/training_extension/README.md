# Fixed-student KD extension

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

This standalone extension imports `experiments/video_kd_pilot/train.py::Model(8)` from the supplied repository. It does not edit the repository's training scripts, re-extract teacher features, change the student architecture, or perform input matching.

The deployment model remains the original three-layer 3D CNN: **19,258 parameters**, an **8 × 64 × 64 RGB** input, a **32-dimensional globally pooled feature**, and a two-class linear head. Training consumes the existing grouped RLVS development split only. All new outputs must be written outside the repository's existing experiment directories.

## Current role

The primary experiment is the original logit loss at `T=2`, with `lambda = 0, 0.1, 0.25, 0.5`. `lambda=0` is the CE anchor. The cloud run uses the same CPU environment for every condition; it must not be treated as a strictly paired comparison with previous CUDA/bfloat16 training.

This code implements a feature-loss option, but merely implementing or checking that option provides **no evidence of an accuracy improvement**. The user's local input-matching experiment is a separate intervention. The default teacher cache retains the repository's original teacher views.

## Reproducible training contract

- The exact repository `Model(8)` and `seed_all(seed)` are imported. The default seed is `20261121`.
- Batch size is 32. Optimizer is AdamW with learning rate 0.001 and weight decay 0.0001. This extension rejects changes to those three settings.
- The batch and flip stream uses `np.random.default_rng(seed + 10000)`: an epoch permutation followed by one flip Bernoulli draw per training clip. A clip's raw/flip teacher target is indexed using the same flip decision as its student input.
- CPU runs use float32. CUDA runs retain the original optional bfloat16 autocast. Both use the original `channels_last_3d` parameter memory format.
- The default training budget is 60 epochs. The predefined selection epochs are **5, 10, 15, 20, 30, 45, 60**. No learning-rate scheduler, dropout, new augmentation, or architecture change is added.
- At these seven epochs, batch-normalization moments are recomputed using only the training clips and their horizontal flips, layer by layer, following `grouped_v2/stopping.py::refresh_bn`. Recalibration runs on a copy, so it cannot change the ongoing training trajectory.
- Checkpoint selection uses validation macro-F1, then lower validation NLL, then the earlier predefined epoch. The fixed-epoch-30 predictions are also saved and can be compared without checkpoint selection.
- By default, there is no whole-training-set inference pass at every epoch. This removes evaluation overhead and does not change optimization or random draws. `--train-metrics` enables those extra passes if the training/validation gap itself is under investigation.
- `config.json` binds each result directory to weights, temperature, stopping schedule, selection grid, data/teacher-target content hashes, repository model code, extension code, device, thread count, PyTorch version, and membership provenance. A mismatch is rejected. A matching interrupted run restarts from its original seed; optimizer-state resume is not implemented.
- `done.json` records hashes of the initial student state and the full permutation/flip stream. These must agree across the paired CE and KD runs of a given fold, seed, and budget.

## Loss and coefficients

The logit term is forward KL from the detached teacher distribution to the student distribution:

\[
L_{\mathrm{logit}}=T^2\,\mathrm{KL}\!\left(
\operatorname{softmax}(z_t/T)\;\Vert\;\operatorname{softmax}(z_s/T)\right).
\]

`--lambda-kd λ` selects the repository's original convex objective:

\[
L=(1-\lambda)L_{\mathrm{CE}}+\lambda L_{\mathrm{logit}}.
\]

Thus `--lambda-kd .5 --temperature 2` preserves the existing loss rather than silently interpreting 0.5 as an additive coefficient. The scalar loss and student gradient at this setting are checked against the repository's actual `loss_terms` implementation, with exact equality on the deterministic algebra fixture.

Advanced explicit coefficients are available:

\[
L=w_{\mathrm{CE}}L_{\mathrm{CE}}+
a_e\left(w_{\mathrm{logit}}L_{\mathrm{logit}}+w_{\mathrm{feature}}L_{\mathrm{feature}}\right),
\]

where `--ce-weight`, `--logit-weight`, and `--feature-weight` provide the weights without renormalization. Explicit CE/logit flags override their `--lambda-kd` defaults.

`--kd-until-epoch 30` sets \(a_e=1\) through epoch 30 and zero thereafter. **The declared CE coefficient remains unchanged after KD stops.** For example, a convex 0.5/0.5 run becomes `0.5 * CE`, not an unannounced switch to `1.0 * CE`. The stopping epoch is a preset experimental intervention; it must not be selected using held-out results. The first cloud comparison does not require a stopping-schedule grid.

## Single-layer feature option

The student's pooled feature is captured immediately before its existing head. A separate, bias-free, training-only linear map projects it into teacher feature coordinates:

\[
P:\mathbb{R}^{32}\rightarrow\mathbb{R}^{512},\qquad
L_{\mathrm{feature}}=\frac1B\sum_i\left[1-
\cos\!\left(P h_{s,i},\operatorname{stopgrad}(h_{t,i})\right)\right].
\]

The projection contains **16,384 training-only parameters**. Its output lies in a subspace of rank at most 32; it does not restore 512 independent dimensions or guarantee preservation of all teacher information. A bias is omitted so that the mapping does not fit a shared teacher offset through an affine constant. Cosine loss compares directions without forcing the student to reproduce the teacher's feature norms.

The map is not attached to the inference model. Its initialization uses a separate local generator and restores the global PyTorch RNG state. Its weights are saved separately, then discarded for deployment. The total number of optimized parameters with this option is 35,642; the deployed student still has 19,258. Teacher logits and teacher features are detached even if a caller supplies tensors that require gradients.

This is a deliberately simple hypothesis test, not a claim that a 32-dimensional student must match a Kinetics teacher. The teacher's pooled representation can contain information irrelevant to binary violence classification. The existing teacher feature cache also uses 16-frame/112-pixel views, whereas the student uses 8-frame/64-pixel inputs. This module does not resolve that mismatch. A supplied replacement cache must preserve clip identities and raw/flip alignment and its preprocessing must be documented separately.

The existing `pretrained_teacher/features.npz` has keys `clips` and `x`, with `x` shaped `(N, 2, 512)`. The feature loader selects training clip IDs in manifest order. It does not use validation or held-out teacher features in the loss.

## Data scope and interfaces

The CLI accepts the full-index pixel cache shape `(2000, 8, 64, 64, 3)`, dtype `uint8`. The cloud development-only cache uses the original manifest indices and fills non-development rows with zeros. The loader selects only `dataset == 'rlvs_full' and fold >= 0`, checks the frozen 924-clip development membership, verifies group separation, and rejects zero/unpopulated selected clips. It never indexes the locked `fold == -1` pixel rows.

The core Python interface is:

```python
from fixed_student_kd import FitConfig, fit, load_development_data

train_rows, val_rows, arrays, targets, features = load_development_data(
    repo, pixels, fold=0, need_logits=True, need_features=False
)
# arrays = [train_x, train_y, val_x, val_y]
record = fit(
    repo, output, 20261121, *arrays, targets,
    config=FitConfig(ce_weight=.75, logit_weight=.25),
    device="cpu",
    val_rows=val_rows[["clip", "index", "label", "group", "fold"]],
)
```

Direct callers must set their desired thread count before `fit`; the CLI handles this with `--threads`. The CLI also records membership and source-path provenance. The tensor interface validates shapes, labels, and finiteness but cannot infer whether a caller has supplied the correct real-world dataset membership; use the manifest loader for the registered experiment.

## Example commands

Run a paired CE anchor:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/training_extension/fixed_student_kd.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --pixels /workspace/scratch/780f9680c736/cloud_audit/data/rlvs_development_rgb.npy \
  --output /workspace/scratch/780f9680c736/cloud_audit/fits/fold0_ce_seed20261121 \
  --fold 0 --seed 20261121 --lambda-kd 0 --temperature 2 --threads 4
```

For the three logit conditions, use separate output directories and set `--lambda-kd .1`, `.25`, or `.5`. Keep fold, seed, inputs, temperature, thread count, training budget, and evaluation rules identical.

An optional feature-only diagnostic uses CE weight 1 and one preset feature coefficient:

```bash
# Use a distinct output and the same --repo/--pixels/--fold/--seed flags.
# This is a configuration example, not a report that this experiment was run.
--lambda-kd 0 --feature-weight .1
```

An optional combined diagnostic can explicitly declare `--ce-weight 1 --logit-weight .1 --feature-weight .1`. Its logit coefficient is additive, so it must not be described as the original convex lambda-0.1 experiment.

For an engineering speed trial only, use real decoded development clips and `--epochs 1 --selection-epochs 1`. `--no-refresh-bn` skips recalibration for that trial; it changes evaluation policy and must not be mixed into the registered comparisons. No random RGB fixture, proxy model, or shortened trial supports a performance claim.

## Outputs

| File | Meaning |
|---|---|
| `config.json` | Complete run identity, coefficients, target/data hashes, environment |
| `membership.csv` | CLI-generated train/validation clip IDs, labels, groups, original indices |
| `curves.csv` | Per-epoch observed training objective components; validation scores at predefined epochs |
| `development.csv` | Seven predefined validation results, including macro-F1, NLL, AUC, accuracy |
| `validation_predictions.csv.gz` | Every validation clip at every predefined epoch: IDs, group, label, seed, probability, both logits |
| `epoch_*.pt` | Raw student states before optional BN recalibration |
| `best.pt` | Selected deployable student state, with recalibrated BN if enabled |
| `last.pt` | Final raw student state |
| `best_projection.pt`, `last_projection.pt` | Separate feature projection states, only when feature loss is active |
| `status.json` | Most recently completed epoch and current batch-stream hash |
| `done.json` | Completed-run metrics, selected epoch, initialization and batch-stream hashes |

`best.pt` intentionally differs in BN buffers from the corresponding raw `epoch_*.pt` when recalibration is enabled. Both load strictly into the unchanged canonical student. `last.pt` is not silently recalibrated.

## Verification and interpretation

Run the small semantic checks with:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/training_extension/check_semantics.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper
```

`semantic_checks.json` records the executed contract checks. These cover the original logit loss and gradient, KL direction and `T²`, unchanged student parameter count and paired initialization, projection RNG isolation and checkpoint schema, teacher detachment, feature gradients, and the stopping-epoch boundary. The fixed algebra tensors test code semantics only. They are not a video experiment and produce no F1/accuracy claim.

The first cloud four-fold/one-seed comparison is a development result. Examine fixed-epoch and independently selected results, corrected versus introduced errors, and group concentration. A coefficient picked after these results is a selected development configuration, not a separately confirmed improvement. Additional seed replication can test whether a promising effect survives training randomness; feature distillation and stopping schedules should be added as separate, limited interventions rather than combined into a full search grid.
