# Exploratory four-real-label follow-up

This experiment was requested **after inspecting the main CMU results**, which showed a strong real gyro-mean prototype. It must not be described as part of the frozen external test.

For each held-out person and each object pair, choose exactly two other people with both genuine directions available. Use seeded permutations 17, 29 and 43, selecting the first two people. From each selected person choose the chronologically first genuine event of each direction. Thus every method receives the same four real labels, exactly two per class and two per person; this removes the class/person allocation mismatch in the earlier OPPORTUNITY four-label schedule. No same-person event enters test and training.

Methods are fixed to the previously used phase ExtraTrees real/plain/physical, balanced phase linear SVM real-only, and real phase/mean12/gyro-mean6 prototypes. No classifier tuning or best-method selection. Use nominal boundaries as primary and the existing ±0.10-second variants as sensitivity, on the identical event cohort. Save exact selected event IDs and all held-person predictions. No further model sweep is planned.
