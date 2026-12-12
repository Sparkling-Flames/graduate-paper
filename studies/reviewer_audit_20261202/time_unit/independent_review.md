# Independent review of the unit × time experiment

Reviewer check date: 2026-12-02. This review does not modify the experiment, select a seed, or rerun its training. It inspects `protocol.md`, `fetch_acc.py`, and `run.py`; independently checks the official raw inputs; and recomputes saved prediction metrics.

## Decision

**The factorial comparison is usable as an exploratory, matched-recording experiment. I found no train/test person leakage, unit-arm cohort mismatch, feature-count error, or incorrect positive-scale powers.** Its strongest interpretation is that the observed cross-platform unit effect survives this particular timing intervention, while a simple per-window RMS normalization is a competitive downstream alternative. It cannot isolate a pure causal effect of timestamp correction or establish the equivalence of normalization and physical unit conversion.

## Independent checks completed

- Reconstructed the exact 1,036-record, 57-person archived sample identity from record, person, platform and class. Read the downloaded raw signals and independently joined the UCSD official magnitude feature by participant UUID and timestamp.
- All 412 Android raw-to-official magnitude ratios lie between 9.8066086 and 9.8066869. All 624 iPhone ratios lie between 0.999999499 and 1.000000513. After the documented Android division, all 1,036 records pass absolute and relative tolerance `1e-4`; maximum absolute errors are `8.72e-6` and `5.00e-7`, respectively. This confirms the raw-file identity and scale match; it does not imply that the official magnitude is an independent physical calibration instrument.
- Independently reproduced the eligibility set: 958 recordings, 56 people. Android contributes 336 recordings from 23 people; iPhone contributes 622 from 33 people. The same recordings supply every arm and three windows each. Rejected Android records comprise 54 shorter than 12 seconds, 12 nonincreasing clocks, and 10 gaps; two iPhone recordings have gaps. Results must use this common support, not the original full sample denominator.
- Checked the author extractor's order of all 22 statistics × 3 axes against the 66 assigned scale powers. Mean/std/extrema/RMS/differences use first degree; variance and energy use second degree; central moments use third/fourth degree; skewness, kurtosis, extrema indices and value entropy use zero degree. The 66-dimensional window RMS implementation normalizes precisely the selected window, uses the same positive scalar for all three axes, and leaves the extractor's other behavior unchanged.
- As an independent spot check, recomputed all 66 RMS-normalized statistics both before and after Android division for each of 24 Android participants' first sampled recordings, three windows each. All 72 windows pass `rtol=1e-7, atol=1e-10`; maximum scaled absolute feature difference is `3.58e-13`. This supplements the main experiment's full-sample signal-level invariance check.
- Checked that a person's fold is fixed, each recording has exactly three windows, and saved prediction metadata agree with the source window inventory. Official-fold predictions cover each window exactly once for each method; each cross-platform test contains precisely the intended target-platform windows. Seed-1 metrics are independently recomputed from confusion matrices, and the all-seed means are checked against the summary.

The machine-readable record, including exact final prediction checks, is [independent_input_validation.json](independent_input_validation.json). The reproducible audit script is [check_time_unit.py](../classifier_audit/check_time_unit.py).

## Material interpretation limits

### Timing is a compound intervention

The legacy arm uses 200 observed samples per window; the timing arm uses 80 resampled observations spanning four seconds. It changes elapsed evidence, interpolation, low-pass filtering, sampling rate, sample count, and the induced feature values. In particular, energy is a sum, value entropy depends on the number and quantization of observed values, extrema indices have different numeric ranges, and first/second differences are per sample rather than per second. This is consistent with the written protocol, but an observed score change must be described as the effect of this **timing/preprocessing intervention**, not solely of correcting an erroneous timestamp.

The legacy and timed windows have equal counts and matched parent recordings, not equal physical duration. At nominal Android and iPhone rates, the first 600 rows cover different durations; the timed branch uses the first 12 seconds. The intervention therefore cannot assign separate causal shares to duration and filtering. No additional training is needed to acknowledge this limitation.

### Interpolation endpoint behavior is small but real

`np.interp` uses only observed samples at or before 12 seconds. When the last such sample precedes 11.99 seconds, the end of the 100 Hz grid is filled with its last value. Among eligible inputs this occurs in 186 Android and 438 iPhone recordings. Maximum constant tails are 41.7 ms (five grid points) and 23.9 ms (three grid points). No eligible record has a gap exceeding 150 ms across the 12-second boundary. The original gap check omits that boundary interval in principle, but the independent scan found no missed long gap in this sample. This is a bounded preprocessing assumption; there is no demonstrated reason to invalidate or repeat the main run.

The polyphase filter additionally uses line padding, and processing occurs over the complete 12-second segment. It is an offline feature comparison, not evidence of online four-second decision latency.

### RMS normalization has access to gravity-containing acceleration

This classifier reads **total acceleration**, including gravity. Window RMS normalization therefore has a strong magnitude reference unavailable in already de-gravitated signals. It may retain useful orientation and relative dynamics while removing global amplitude. Its competitiveness here directly challenges the need to estimate units for this particular classifier. It does not show that the de-gravitated six-axis unit checker is universally unnecessary, and it does not recover physically meaningful acceleration or preserve absolute movement intensity.

Close average macro F1 values do not establish statistical equivalence. Likewise, 20/20 favorable classifier seeds describe stability to this tree RNG, not 20 independent datasets or a 100% success probability on new populations. Evaluation of further claims should keep the 56 participants as the clustering units.

### Software and target-task scope

This extension uses Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. The archived older classifier report used Python 3.11.7, NumPy 1.26.4, pandas 2.3.1 and scikit-learn 1.2.2. Within this experiment, every arm uses the same environment, cohort, features and paired seeds; the comparisons remain interpretable. Absolute numbers cannot be treated as a reproduction of the older run, which also used four windows per recording and a larger sample.

The new experiment intentionally removes audio and location to isolate acceleration processing. Its labels still combine activity and behavioral context into 15 classes. Low absolute macro F1 does not prove that the remaining unit error is the principal bottleneck; many context distinctions may be poorly observable from acceleration alone. The experiment is a diagnostic comparison, not a claim to a complete state-of-the-art recognition system.

## Recommended reporting

Report the two directions separately and retain native, physical-conversion, and RMS-normalized arms under both timing settings. State the unchanged-unit iPhone convention and the Android division explicitly. Show the common eligible support and all 20 seeds without treating the seeds as independent validation samples. Use the result to decide whether the main manuscript should emphasize a new unit detector or an auditable processing chain; do not add model complexity solely to beat a strong, simple normalization baseline.
