# Timestamp and unit audit: exploratory extension fixed before scoring

Date: 2026-12-02. Base repository commit: a0b7f45daa7b51e890f826b658fbafd2b90312f6.

The previous analysis establishes a real raw/official-feature scale difference and observes different elapsed durations for nominal 200-sample windows. This extension asks whether unit harmonization remains useful when elapsed time is also made consistent. It is exploratory, prompted by the existing results; the protocol is written before computing the new classifier scores.

## Inputs and sampling

Reconstruct the existing `imu_next/classifier/select_records.py` cohort from the official original-label, location, feature and platform ZIPs and the pinned author notebook. Verify the 1,036-record support table before any outcome analysis. Retrieve only selected acceleration members with HTTP ranges and verify their ZIP CRC. Do not fetch the complete multi-gigabyte raw archives. Author feature function: pinned Git commit 6f46185013cfa568c6813e2ce55938abe7f0306b.

The main extension uses acceleration alone to isolate timing and units. Audio and geographic coordinates are not model inputs. All four factorial arms use exactly the same eligible physical recordings, with three windows per recording. The legacy arm takes the first 600 rows, split into three 200-row windows. The timestamp arm uses the first 12 seconds, split into three real four-second windows at 20 Hz: interpolate to 100 Hz, then `scipy.signal.resample_poly` with factor 1/5. At most 12 seconds of each input are used for this arm. Eligibility requires finite data, strictly increasing timestamps, at least 12 seconds, and maximum intersample gap at most 0.15 seconds within the 12-second segment. Exclusions and per-platform support must be published. This is an offline feature comparison, not a streaming latency claim.

Units form a separate factor: native values, or Android values divided by 9.80665 with iPhone unchanged. The author's 66 acceleration statistics are applied unchanged to every window, resetting the per-record row index for both timing arms. Keeping equal window count does not equate the elapsed physical evidence in the legacy arm; this difference is the exposure being tested, not a hidden matched-time claim.

## Models and evaluation

Use the author's ExtraTrees settings: eight trees, entropy, balanced class weights, square-root feature selection. Report all seeds 1 through 20, paired across arms; do not select the best seed. Evaluate official five-fold person holdout (pool out-of-fold predictions) and both platform-transfer directions. Random-window scores are secondary checks only. Primary outcome is 15-class macro F1, alongside accuracy and person counts. Do not subtract scores from the published 97.10% accuracy: its exact test identities are unavailable and this cohort is smaller and enriched by class.

A scale-free acceleration baseline normalizes each window by its three-axis RMS (positive scalar; no per-axis rotation or centering), then extracts the same 66 statistics. This removes global unit information exactly in real arithmetic and supplies a strong alternative to provenance-based conversion. It does not estimate physical units, preserve absolute activity intensity, or replace a unit audit.

Also test the extractor's known positive-scale equivariance: first-degree statistics scale by c, energy/variance by c^2, central third/fourth moments by c^3/c^4, and skewness/kurtosis/extremum indices/value entropy remain invariant, subject to rounding. This is an implementation/measurement check, not a claim to a new theorem.

## Interpretation

Compare paired unit effects within each timing arm and timing effects within each unit arm. Score differences include the effects of altered duration, sampling and feature statistics; this design cannot assign separate causal shares to all three. No positive outcome is required. If the download or exact cohort reconstruction fails, archive the failure and limit conclusions to completed checks. A second independent processing chain remains necessary before broad publication claims.
