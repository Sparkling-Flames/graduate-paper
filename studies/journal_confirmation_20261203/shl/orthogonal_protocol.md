# SHL validation: orthogonal training-channel substitution

Protocol written before the additional model fits, 2026-12-02 UTC.

## Question

The repository's natural-update paired experiment changes both the GPS training
observation and the Wi-Fi training context when moving from the `seen` diagonal
to the `unseen` diagonal. Does changing only the Wi-Fi channel alter the relative
performance of published SNR and RMS SNR, after GPS observations, labels, training
count, background rows and test seconds are held fixed?

## Data and design

Use only the official SHL Challenge 2021 validation ZIP (11,381,456 bytes), pinned
author Wi-Fi feature code, and the repository's existing source tracing and pair
selection. Do not search datasets, classes, seeds, thresholds or model families.
Use the same 528 paired target seconds, same background, same 8-tree ExtraTrees
configuration, representations, and seeds 1--20. The output directory is a
separate scratch audit, leaving the repository unchanged.

For each paired update A/B and each complementary training arm, retain the
selected anchor's GPS and label and either (i) retain its actual Wi-Fi context or
(ii) replace only Wi-Fi by the opposite update's actual anchor context. Because
pair members have the same date and activity, the training label vector is
identical. The test GPS, Wi-Fi and labels never change. This yields four cells:
same-update GPS / same-update Wi-Fi; same-update GPS / other-update Wi-Fi;
other-update GPS / same-update Wi-Fi; other-update GPS / other-update Wi-Fi.
Here 'same-update GPS' means the GPS anchor associated with the target's Wi-Fi
update; this is a temporal-proximity control, not an assertion that GPS itself
is reused. Source seconds and actual temporal gaps will be reported.

First reproduce the ordinary single-prefix diagonal using training-only
one-hot encoding and compare to archived predictions. Then fit the orthogonal
design for the original single prefix and all six author fields using a common
one-hot vocabulary learned from the union of both eligible anchor pools plus
the same background. No target feature rows or target labels are used to learn
this vocabulary. All four cells therefore have the same input dimensionality
and ExtraTrees max_features budget. This is a deliberately modified sensitivity
analysis and is not a reproduction of the original pipeline's exact scores.

Primary quantities: for each GPS proximity level, effect of same versus other
Wi-Fi on macro F1 and on RMS-minus-published macro F1; the corresponding
interaction; numbers of actually changed Wi-Fi values; exact source exposure;
and training/test support by date and class. Also report converted SNR, with no
selection or tuned significance cutoff. Algorithms seeds share the same data
and are not independent participants. The design is an interventional diagnostic
on the existing same-date, same-class sample, not a new independent collection
or a cross-user deployment evaluation.

## Raw-source checks

Compare donor payloads excluding timestamps at full BSSID/SSID/RSSI/frequency/
capability resolution, in addition to published categorical values. Quantify
backfilled future sources, source ages, primary anchor-target gaps, and paired
opposite-anchor gaps. Do not output network names, addresses, coordinates, or
other raw identifiers. Distinct logged timestamps alone cannot distinguish a
fresh wireless scan from repeated reporting of a cached scan.
