# CMU-MMAC independent kitchen check — design before scoring

Date: 2026-12-02. Baseline under review: `7f04fca`.

Question: does physically corrected reversal help on another kitchen, and does it beat using the same small pool of genuine labels directly? This is an external-dataset check, with models trained inside CMU-MMAC; it is not a model transfer from OPPORTUNITY.

Use all public Brownie annotation sessions having downloadable wired forearm IMUs and wearable-camera timestamps. Keep all labelled fridge open/close and cap twist_off/twist_on events with sufficient sensor coverage. Missing sessions and exclusions must be reported. The two pairs, provided event boundaries and known object are inherited from the proposed next experiment, not selected by their recognition scores.

Read the official annotation frame-offset table and the official camera timestamps. Map annotations into absolute sensor time, not into sample indices assuming simultaneous file starts. Check camera identity, raw/synchronized timestamp conventions, sample coverage and sensor field names before classification. If the mapping cannot be verified, report a feasibility result without treating recognition numbers as external validation. Do not tune offsets to classification scores.

Primary representation: both forearms (Microstrain IDs 2794 and 3337), first six fields (accelerations and rotational velocities), 64 equally spaced event-time points averaged into 16 bins. Leave one person out. A separate binary model for each action pair. Primary learner: fixed ExtraTrees(128, min_samples_leaf=2, seed=17), inherited from the original study. Compare source-only plus plain reversal, source-only plus reversal and gyro sign change, and source-only plus sign change without time reversal, from each source direction. Report each real target direction separately.

For fixed label budgets, start with all available source-direction events in training people, then replace 2 or floor(N/2) selected events with genuine opposite-direction events from training people. Three fixed seeds: 17, 29, 43; sample people round-robin where possible. All compared methods receive the identical real examples. Compare real-only, plain augmentation and physical augmentation with the inherited trees. Add a class-balanced linear SVM and nearest class-mean waveform with channel scaling fit only on genuine training signals. A two-example prototype is a substantive comparator, not an optional weak baseline. Full real bidirectional training is a ceiling with twice the label budget and must be labelled accordingly.

Sensitivity, not a way to choose the best result: boundaries shifted jointly by ±0.10 s; do not report whichever shift gives best performance as primary. Any further variants triggered by these results must be labelled exploratory.

Inference unit is person and action pair. Do not present the small number of events as hundreds of independent people, or three sample seeds as independent experiments. This study cannot establish continuous-stream activity detection, unseen-object generalization, or actual saved annotation minutes.
