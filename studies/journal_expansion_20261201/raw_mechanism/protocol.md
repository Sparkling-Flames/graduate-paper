# Raw signal and observation duration diagnostic

Written before downloading this cohort's raw prefixes or computing new outcomes.
This is an exploratory extension of previously inspected HAR-PMD data, not a new
independent external validation dataset.

## Cohort

Use the numerically first participant for each distinct published device name,
then all six indoor activities. This selects 240 recordings / 40 participants /
40 device names from the existing manifest, without selecting on unit errors.
Use the archived 96-second eligibility rule: 216 recordings / 36 participants /
36 device names qualify; 24 recordings fail continuity. Every duration uses
the same eligible cohort and the same starting point. Reuse the exact byte
ranges of the earlier download, verifying HTTP Content-Range and ZIP member
names. These are partial decompressions; no full-member CRC claim is made.

## Questions and fixed views

1. Does a shorter observation (12, 24, 48 seconds versus 96 seconds) change unit
   errors or confidence? Compare within recording. Each duration consists of
   complete 3-second windows and four consecutive equal subgroups.
2. Is the native linear-acceleration to gyroscope ratio sensitive to the
   definition of gravity removal? Compare native LAcc, Acc minus published Gra,
   and a fixed third-order 0.3 Hz high-pass on raw Acc. This last view approximates
   the DAGHAR UCI source signal definition; it is a diagnostic requiring raw
   acceleration, not an extra-input-free deployment claim. Gyroscope is unchanged.
3. Can local offset removal distinguish static residuals from movement? Add a
   per-3-second-window demeaned acceleration view, with the same demeaning
   applied to source windows before calculating its reference. Gyroscope is
   unchanged. This is a fixed operator, not a target-tuned filter.

Resample using the archived 100 Hz interpolation followed by 1/5 polyphase
resampling to 20 Hz. Raw-Acc high-pass filtering is performed on the 100 Hz
96-second segment before resampling (offline zero-phase filtering, with edge
effects explicitly part of this diagnostic). Shorter durations slice the same
processed segment; they therefore measure statistical observation length,
not an online latency guarantee. Native 96-second statistics must reproduce
the archived output to numerical tolerance before analysis is accepted.

## Evaluation

Generate paired SI and g encodings of each recording. Acceleration candidates
are keep or multiply by 9.80665; gyroscope is known rad/s. Reuse paired ratio,
separate medians, and acceleration q75. Use the original UCI source reference
(except the source-demeaned view), original fixed selectivity rule, forced
decisions, and a shared fixed 13/17 file coverage ranking: subgroup agreement
descending, distance ascending, deterministic seed-917 shared tie ticket.
Report low-motion strata, activity, and full per-record results. A lower error
count on this previously examined dataset motivates further evaluation; it
does not establish a new universally superior algorithm.

No filter cutoff, cohort, or duration is selected after seeing these outcomes.
