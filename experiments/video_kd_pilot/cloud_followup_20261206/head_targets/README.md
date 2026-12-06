# C = 0.1 teacher-head training targets

> 本节中的工作区路径记录原始执行位置。移入仓库后的完整命令与独立输出目录见[分步复现](../REPRODUCING.md)；原始结果中的路径字段保留用于追溯。

`teacher_C0p1_training_logits.csv.gz` is ready for the unchanged trainer's `--teacher-logits` option. It contains **2,772 training clip–fold rows**: 704, 705, 698, and 665 clips for outer development folds 0–3. Only each outer fold's training clips were used to fit its head and create its exported targets.

The fitting prescription exactly matches `cloud_audit/gradient_probe.py`:

```python
LogisticRegression(C=.1, tol=1e-8, max_iter=5000).fit(
    training_raw_and_flip_features.reshape(-1, 512),
    np.repeat(training_labels, 2),
)
```

The features are the existing frozen R3D-18 features. They are not centered, normalized, standardized, or input-matched in this intervention. There is no feature loss in the prescribed C=.1/logit-KD experiment. The default binary logistic head uses L2 regularization and the `lbfgs` solver; all four fits converged without convergence warnings, after **168, 125, 162, and 172 iterations**.

The CSV columns are `clip, group, label, clip_fold, fold, raw, flip`. `fold` identifies the fitted outer-fold head; `clip_fold` is the clip's original development fold, and is always nonnegative and different from `fold`. `raw` and `flip` are signed class-1 decision margins. The existing trainer converts each margin `m` to two logits `[-m/2, +m/2]`.

Example additional flags for the fixed-student trainer:

```bash
--lambda-kd .5 --temperature 2 \
--teacher-logits /workspace/scratch/780f9680c736/cloud_audit/head_targets/teacher_C0p1_training_logits.csv.gz
```

Keep the fold, seed, student inputs, optimizer, budget, and evaluation rule paired with the CPU C=1 / lambda=.5 anchor. Use a distinct output directory. Validation was not used to fit, calibrate, or choose this head prescription. No validation or locked-test logits are exported here. The resulting student validation scores are still development results.

The original repository's C=1 head used its original solver defaults, whereas this requested refit explicitly uses `tol=1e-8` and `max_iter=5000`. That numerical-solver difference should be disclosed when describing the comparison; this folder does not silently replace the original C=1 targets.

## Numerical audit against the archived C=1 head

The current main branch's `pretrained_teacher/head_diagnostics/diagnose.py::fit_head` explicitly uses `solver="lbfgs", tol=1e-8, max_iter=5000` for all C values, including C=.1. Our C=.1 fitting prescription therefore matches that diagnostic, as well as `cloud_audit/gradient_probe.py`. The historical, actually distilled C=1 head in `pretrained_teacher/teacher.py` used `LogisticRegression(C=1,max_iter=2000)` and its original defaults. A fitting-prescription match is not a claim of bitwise equality across scikit-learn/BLAS environments.

To measure the numerical difference, C=1 was refitted with the tighter settings in each outer training fold and compared with the archived margins **on that fold's training raw/flip features only**. The prepared C=.1 targets were not changed. The same tighter-tolerance C=1 margins were also compared with C=.1 to provide a scale reference.

| Fold | C1 tight vs archive: mean absolute margin difference | Maximum absolute margin difference | Mean absolute probability difference at T=2 | Maximum absolute probability difference at T=2 | Changed training-view decisions |
|---|---:|---:|---:|---:|---:|
| 0 | 0.000365 | 0.001607 | 0.000006 | 0.000053 | 0 / 1,408 |
| 1 | 0.001046 | 0.004865 | 0.000014 | 0.000117 | 0 / 1,410 |
| 2 | 0.000538 | 0.002261 | 0.000007 | 0.000068 | 0 / 1,396 |
| 3 | 0.000535 | 0.002549 | 0.000009 | 0.000088 | 0 / 1,330 |

The probabilities above are fractions in [0,1]; for example, 0.000117 is 0.0117 percentage points. All **5,544** training-view decisions remain unchanged. These are repeated training views across folds, not 5,544 independent clips.

By comparison, C=.1 tight versus C=1 tight changes margins by **2.944–3.228 on average in absolute value**, and T=2 probabilities by **0.0612–0.0657** on average. The C1-tight/archive difference is only **0.011–0.034%** of that mean absolute margin-change scale and **0.0095–0.0222%** of its mean absolute T=2 probability-change scale. This supports describing the target change as predominantly the effect of stronger head regularization. It does not prove that a nonconvex student's entire optimization trajectory would be identical under the two nearly equal C=1 targets.

The audit includes differences due to numerical environment and reproducibility as well as tolerance; it does not isolate the tolerance parameter as a separate causal intervention. No validation or held-out scores were computed, and no additional student was trained.

Audit artifacts:

- `c1_solver_comparison.csv`: per-fold mean/max absolute differences in margins and T=2 probabilities, plus changed-decision counts.
- `c1_solver_margin_differences.csv.gz`: every analyzed training clip/view and both comparisons, permitting independent reconstruction.
- `c1_solver_effect_scale.csv`: numerical-difference magnitude relative to the C-change magnitude.
- `c1_solver_audit_provenance.json`: solver settings, source-code hash, environment, fit iterations, and verification that the C=.1 target file hash stayed unchanged.
- `audit_c1_solver_difference.py`: reproducible training-only audit.

## Audit files

- `head_C0p1_fold*.npz`: fitted coefficients, intercepts, class order, C, tolerance, iteration limit, and iteration count.
- `heads.csv`: head metadata and checkpoint SHA-256 values.
- `training_membership.csv`: exact fitted/exported clips, original row indices, labels, groups, and folds.
- `provenance.json`: source features and manifest hashes, output target hash, fit settings, environment, and scope.
- `build_c01_targets.py`: reproducible construction, including convergence and CSV-alignment checks.

Reproduce:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/head_targets/build_c01_targets.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --output /workspace/scratch/780f9680c736/cloud_audit/head_targets \
  --threads 2
```

Reproduce the numerical audit after creating C=.1 targets:

```bash
/workspace/scratch/780f9680c736/kd_runtime/bin/python \
  /workspace/scratch/780f9680c736/cloud_audit/head_targets/audit_c1_solver_difference.py \
  --repo /workspace/scratch/780f9680c736/graduate-paper \
  --output /workspace/scratch/780f9680c736/cloud_audit/head_targets \
  --threads 2
```
