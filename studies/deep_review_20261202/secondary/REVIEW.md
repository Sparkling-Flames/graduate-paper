# Secondary directions: independent audit

Audit date: 2026-12-02. Source snapshot: `5fb32c4f0a755146ff0dedc12738dcefa375ed22`, `<repo>`. Only saved predictions, protocols and code were used for computation. No new raw data, model refit, subject, or confirmatory test was added. Original experimental files were not changed; this directory contains newly added audit artifacts.

## Decision

1. Keep the unit/multimodal mechanism manuscript as the main paper; secondary evidence reviewed here gives no reason to divert it into synchronization or label procurement.
2. Keep inverse-action transfer as a bounded second project. Its best new question is which representation needs temporal information under a fixed real-label budget. Do not preserve the already-refuted closed-path explanation.
3. Downgrade synchronization from an independent near-ready paper to a small falsification experiment. Period ambiguity is established prior knowledge; current evidence shows a property of one scoring model and negative distribution, not a demonstrated clock-recovery method.
4. Fold donor sensitivity into inverse-action transfer as a robustness/label-budget RQ. Current prediction-flip statistic does not justify a third paper or a donor-selection algorithm.
5. Keep stair-opening errors as an annotation/evaluation boundary case. They do not estimate human, annotation, or algorithmic latency separately.

These are prioritization judgments, not acceptance-probability estimates.

## A. Synchronization: actual estimand and robustness

`paired_devices/test_pairs.py` trains a leave-one-person-out ExtraTrees discriminator on matched pairs and within-person, within-activity-bout pairs separated by at least 12 seconds. It consumes correlations of wrist/ankle acceleration magnitudes and envelopes over lags ±0.5 seconds. It does not train on one-period hard negatives. `cycles.py` evaluates shifted pairs using that same model, retaining a preceding and following window in the same bout. The period comes from preceding ankle-magnitude autocorrelation over 0.4–1.4 seconds, not foot-contact ground truth. The same 1,077 target windows are reused at each shift.

The reported `true_wins` is the fraction of target windows for which the synchronized pair receives a greater score than that same window's shifted pair (half credit for ties). It is not synchronization accuracy, AUROC, clock-offset error, or an estimate of fundamental identifiability.

### Saved tables reproduced

| Offset | Window-weighted win rate | Person-equal win rate |
|---|---:|---:|
| Distant negative | 88.858% | 86.226% |
| Half estimated period | 86.722% | 86.981% |
| One estimated period | 57.521% | 57.062% |
| One-and-half estimated periods | 87.744% | 88.220% |

All eight people have lower win rate at one period than at both half-period offsets. Thus the aggregate pattern is not created solely by weighting people with more windows. It remains conditional on this dataset/model/shift construction.

| Activity | Windows / people | Half | One | One-and-half |
|---|---:|---:|---:|---:|
| Walking | 467 / 8 | 92.72% | 60.17% | 92.93% |
| Running | 186 / 6 | 53.76% | 53.23% | 60.75% |
| Nordic walking | 424 / 7 | 94.58% | 56.49% | 93.87% |

Running does not show the large half-versus-whole contrast. A paper must not describe the pooled effect as uniform across gait activities. Correlation of ankle magnitude with its one-period shift is 0.852 in the aggregate, independently supporting repetition of this representation; it does not prove that all information in raw signals is unidentifiable.

The earlier heuristic that stronger motion enables alignment is also confounded by activity. `sensor_windows.csv` gives active-minus-quiet win rates of 27.21 percentage points within person, but only 0.31 points after the quartiles are formed within person and activity (69.04% versus 68.73%). A motion-amplitude gating method is not yet supported.

### Missing distinction and decisive experiment

Wrist and ankle have physiological phase differences. A cross-correlation maximum is therefore not automatically a clock offset. The model currently scores whether a pair resembles synchronized training examples. It has not recovered unknown temporal shifts.

The minimum useful next experiment should freeze on training people: near-period hard negatives, a lag-retrieval baseline calibrated for wrist/ankle phase, and a longer-context/multi-window baseline. Inject known offsets into hardware-synchronized records; evaluate held-out people using absolute lag error, failures near integer periods, and risk versus abstention/coverage. Compare periodic stable segments with transitions at the same observation-time budget. The key hypothesis is whether training on whole-cycle errors resolves them. If yes, the current result is mainly a negative-sampling failure. If no, test whether longer context or a different representation resolves it before claiming inherent signal ambiguity. The possible contribution is an empirically reliable way to select or reject alignment windows, beyond direct lag-estimation baselines. It is not the discovery that periodic signals have repeated correlation peaks.

No raw cache was available for the hard-negative refit, and no such result is claimed here.

## B. Donor sensitivity: exact reproduction and interpretation

The saved CMU table contains 19,125 predictions over methods, donors and events, but only 47 distinct real events. Per-event predictions are averaged over donor pairs excluding that event's person. Counts of donor combinations are not new actions or independent test observations.

| Task / method | Events / people | Event-equal accuracy | Person-equal accuracy | Pair-change flip | Always correct / always wrong |
|---|---:|---:|---:|---:|---:|
| Cap / gyro template | 23 / 12 | 57.99% | 58.00% | 40.80% | 0 / 0 |
| Cap / physical tree | 23 / 12 | 62.82% | 63.46% | 41.12% | 0 / 0 |
| Fridge / gyro template | 24 / 11 | 92.50% | 92.22% | 5.93% | 14 / 1 |
| Fridge / physical tree | 24 / 11 | 83.52% | 83.33% | 11.88% | 9 / 2 |

For each binary test event with n eligible donor pairs and k positive predictions, the pair-change flip probability is exactly `2*k*(n-k)/(n*(n-1))`. Equivalently, if q is accuracy across those pairs, it is `2*q*(1-q)*n/(n-1)`. Therefore it is a restatement of conditional prediction instability; it is not independent evidence for a specific donor mechanism. All checked-in donor flip statistics were reproduced to numerical precision.

The CMU design chooses the first usable record of each direction per donor. Changing donor changes person, exact execution and possibly hand/role. Those factors are not identifiable separately. Moreover, comparing whole donor-pair accuracies also changes which subjects are eligible for testing; naive best-pair ranking can add a test-composition confound.

Existing `choose.py` performs two-person mutual validation on the four available labels, ties favoring the gyro template. Saved calibration hits and predictions reproduce CMU method-selection results exactly. The rule was designed after seeing the kitchens' rankings, although it does not directly use the current test events. OPPORTUNITY overall selection accuracy is 75.4%, below fixed physical-tree 79.6%; CMU fridge selection is 91.57%, below fixed gyro-template 92.50%. The cap result is 60.99%, below fixed physical-tree 62.82%. Changing the tie rule changes CMU fridge to 86.30%. There is not a demonstrated generally useful selection algorithm.

The next donor RQ belongs inside inverse-action transfer: at the same four labels, is a second person more valuable than a repeated execution or an actual reverse-direction label? Use repeated-trial data to hold person fixed when changing execution and hold trial count fixed when changing person. Freeze any selection policy using separate training people; compare with random donor choice on new test people. A policy must improve accuracy or reduce label cost, not merely alter predictions.

## C. Inverse-action comparison: what the reversal does and does not show

The often-mentioned cross-kitchen ranking reversal compares a physical-augmentation tree with a different representation/classifier, a gyro-mean template. That is a useful practical comparison, but does not isolate whether physical augmentation works.

| Data/task | Real-only tree | Duplicate tree | Sign-only tree | Physical reversal tree | Real gyro template |
|---|---:|---:|---:|---:|---:|
| OPPORTUNITY all objects | 71.45% | 73.15% | 73.82% | 79.63% | 70.37% |
| CMU fridge | 77.31% | 78.70% | 86.94% | 83.52% | 92.50% |
| CMU cap | 53.43% | 54.19% | 61.79% | 62.82% | 57.99% |

With the learner held fixed, physical augmentation improves all three shown settings relative to real-only training. The isolated extra contribution of temporal reversal, relative to sign-only augmentation, is +5.82 points in OPPORTUNITY, −3.43 in CMU fridge, and +1.03 in CMU cap. Thus a stronger next question is when direction statistics suffice and when phase/time ordering helps, with object and acquisition context explicitly retained. Do not say the second kitchen refuted physical augmentation just because another classifier won.

The latest UTD results also supersede the original closed-path explanation. `utd.py` uses source-direction-only training records; a three-dimensional mean angular-velocity prototype and its negative classify circles correctly for both source directions, all held-out people and all two-donor combinations. The 64 physical events are reused across choices; they are not 64×21 independent events. Signed skeleton area also retains clockwise/counterclockwise direction. A closed trajectory can carry direction, so the earlier claim that closure explains reversal failure must be withdrawn. Representation choice was decisive in the current evidence.

This retains a worthwhile second project, but it narrows its mechanism. Predictive boundaries or decision rules should be tested prospectively rather than choosing an explanation after each object-level result.

## D. Stair opening: new re-tabulation

Exactly 28 bouts from seven people satisfy the repeated up/down sequence. Both ankle-only and fused classifiers classify the first four-second window correctly 0/28 times. In the ankle-only model those 28 predictions are: sitting 7, standing 16, ironing 5. None is predicted as level walking or the opposite stair direction. The second window is correct 23/28; the third is 24/28 (ankle) or 26/28 (fused).

Ten-second-trimmed interiors reproduce the original ankle counts: up 179/182 and down 136/139. This is a sharp boundary effect, not simply upstairs/downstairs confusion. The independent unit remains seven participants with repeated bouts. Without independent physical onset, it cannot tell whether annotation starts before motion, the signal transitions gradually, or the classifier delays its response. Do not attribute it to a four-second physiological response or an algorithmic detection delay.

## E. Primary literature and precise relevance

1. **Robert V. Schulte, Erik C. Prinsen, Leendert Schaake, Jaap H. Buurke (2022). “Synchronization of wearable motion capture and EMG measurement systems.” 2022 International Conference on Rehabilitation Robotics (ICORR). DOI: 10.1109/ICORR55369.2022.9896587.** Official institutional PDF: https://ris.utwente.nl/ws/portalfiles/portal/287498870/10.1109_icorr55369.2022.9896587.pdf . The authors explicitly discuss multiple correlation peaks from repeated steps and failure of short windows. This is direct prior art against novelty of periodic ambiguity; their paired accelerometers are co-located, leaving cross-body differences open.

2. **Dominik Schürmann, Arne Brüsch, Ngu Nguyen, Stephan Sigg, Lars Wolf (2018). “Moves like Jagger: Exploiting variations in instantaneous gait for spontaneous device pairing.” Pervasive and Mobile Computing, 47, 1–12. DOI: 10.1016/j.pmcj.2018.03.006.** Official accepted-manuscript PDF: https://acris.aalto.fi/ws/portalfiles/portal/19264736/siggpervasivecomputing.pdf . It uses deviations of individual cycles from a recent mean gait to derive shared device fingerprints, and discusses body-location differences. Same-body pairing and temporal discrimination must be distinguished from activity classification.

3. **David Kostolani, Florian Wolling, Sebastian Schlund, Florian Michahelles (2026). “Broken time, stable models? Evaluating desynchronization robustness in wearable human activity recognition.” Frontiers in Computer Science, 8, 1873283. DOI: 10.3389/fcomp.2026.1873283.** Official full text with PDF control: https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1873283/full . It systematically studies offsets/skew and model-dependent effects on HAR; effects differ with synchronization during training and inference. Its problem overlaps the broad observation that HAR scores respond unevenly to desynchronization. **The publisher is Frontiers in Computer Science. The TU repository metadata says “Frontiers of Computer Science” and gives a mismatching ISSN; do not use that metadata to infer a CCF venue.**

4. Additional recent prior, not a peer-reviewed article: **Christoff Kügler (2026). “Accuracy of marker actions for the offline synchronization of wearable devices.” Diploma Thesis, Technische Universität Wien. DOI: 10.34726/hss.2026.120634.** Official repository and PDF: https://repositum.tuwien.at/handle/20.500.12708/226907 . A controlled 17-IMU study examines eight marker actions and explicitly discusses ambiguity with periodic/low-dynamic actions.

Primary-source links above are provided for independent verification.

## Reproduction artifacts

Run `python studies/deep_review_20261202/secondary/audit_secondary.py`.

- `checks.json`: headline results and limitations.
- `cycles_recomputed.csv`, `cycles_subject_contrasts.csv`, `cycles_by_activity.csv`: pooled/person/activity comparisons.
- `donor_events_recomputed.csv`, `donor_summary_recomputed.csv`: donor sensitivity and correctness at original event denominator.
- `cmu_selection_verified.csv`, `selection_choice_counts.csv`: exact re-scoring of existing mutual-validation gate.
- `stairs_windows_recomputed.csv`, `stairs_by_ordinal_window.csv`, `stairs_first_window_confusions.csv`, `stairs_interior_10s.csv`: opening/interior checks.

These files are reproducible exploratory audits, not frozen prospective evidence.
