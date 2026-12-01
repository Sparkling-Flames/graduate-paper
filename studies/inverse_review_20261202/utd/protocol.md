# UTD independent reviewer check (exploratory, 2026-12-02)

The existing 7f04fca scores and the raw class-level channel means were inspected before this analysis. This is a mechanistic follow-up, not a preregistered independent benchmark. No held-person labels select a feature set, correction, crop, or classifier. Report every configuration, both source directions, and all eight held people.

Source: the three official UTD-MHAD ZIP archives, retrieved from https://personal.utdallas.edu/~kehtar/UTD-MAD/. Official Sample_Code/show_inertial.m identifies columns 1–3 as acceleration (g), columns 4–6 as angular velocity (degrees/second); the original mapping is correct.

Test the hypothesis that complete-segment reversal fails because the tree separates real from synthetic endpoint artifacts, rather than because a closed path cannot reverse.

1. Independently load the 192 real trials for actions 1,2,9,10,24,25. Retain the published 16-bin representation and LOSO 128 ExtraTrees, leaf size 2, random state 17.
2. With only the source-direction real labels, compare physical reversal, plain reversal, and angular sign flip. Fixed representations: all 96 values; six per-channel means; three gyro means; all gyro phases; all accelerometer phases. The all-channel means remove temporal phase, so physical and sign-only are mathematically identical there.
3. Fixed preprocessing: none; subtract each trial's final 10-sample gyro mean before phase binning (an unverified endpoint bias estimate, not calibrated ground truth); subtract each trial's gyro mean (removes net rotational information, diagnostic only). Keep acceleration unchanged. Do not call final 10 samples objectively static: that is part of what needs checking.
4. Record per-event predictions, train-source-vs-synthetic accuracy, synthetic/real feature distributions and feature importance. Since source real and synthetic labels coincide with domain, training accuracy alone is not evidence of inverse-action learning.
5. Independently join the 192 skeleton trials. For hand-minus-shoulder, smooth with the published 3-frame median, compute translation-invariant signed area vector A = (1/2) sum_j r_j cross r_(j+1), including closing edge. This is zero for backtracking and reverses sign under time reversal for any closed or open polygon. For CW/CCW report all three components and person-wise signs. Classification uses only source mean area and its exact negative under a nearest-centroid rule, scaling by source standard deviation. No axis chosen from test labels. Net displacement alone does not characterize direction on loops.
6. Optional symmetric boundary trim is restricted to a fixed middle 80% of each recording, applied to all labels identically. All outputs remain exploratory.

The two-label true-template figures in 7f04fca will be independently recomputed if raw processing changes their comparison. No new experiment will be represented as independent participant replication; the same eight people are reused.

## Second exploratory step, after the mean-feature tree results

The mean-feature ExtraTrees results motivated an additional, explicitly post-hoc baseline. `simple_rules.py` evaluates fixed nearest centroid and 1-nearest-neighbor classifiers on full phase, six channel means, and three gyro means. Each fold has only 28 source-direction real labels and 28 synthetic reversed labels. Scale is the source-only channel standard deviation over all samples and phases, matching the real-prototype comparison. Both labels and all configurations are reported. This step does not create new independent evidence: it isolates the importance of representation and classifier choice on the same 192 trials.
