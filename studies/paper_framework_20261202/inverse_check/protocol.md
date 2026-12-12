# Exploratory OPPORTUNITY four-label fridge check

Date: 2026-12-02. Written before computing this check; original datasets/results and user's claim already known. Not a preregistered confirmatory study, and not a reproduction of the unavailable local crosscheck.

Use the existing 802-event paired cache of commit 46acba3. Restrict to fridge, 256 events, leave one of four people out. Seeds 17, 29, 43. Use existing phase waveforms and unchanged ET 128 trees/min_leaf 2/seed 17. No hyperparameter choice.

Label allocations: (1) original B4 selection (first four source-open pairs in prior schedule; replace first two with closes); (2) first two source-open pairs in the same schedule and take both directions from each, thus exactly two training people each providing one open and one close; (3) CMU-like person permutation selects two people then first indexed open and first indexed close per person. All contain exactly four real labels, two of each class.

Methods: real ET, plain reversal ET, physical reversal ET, real balanced linear SVM, real full-phase nearest class prototype, real gyro-mean nearest class prototype. All methods within a configuration receive the identical four labeled events. Prototype scaling uses only real training samples. Predictions and selections retained. Test participants and labels never used in model/representation choice. No altered event boundaries or additional exclusions. Descriptive exploration only; three label seeds are not independent cohorts.
