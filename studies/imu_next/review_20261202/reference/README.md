# Archived anonymous window inventory

This is a byte-identical copy of the already published table at commit
`52ec77919f8129867bec91ec17a6f4c18a313f4f`, path
`studies/reviewer_audit_20261202/time_unit/window_inventory.csv`.
It has 2,874 windows, 958 recordings and 56 anonymous participant identifiers.
The source and SHA-256 are recorded in [provenance.json](provenance.json).

`review_table()` now reads this local copy first. A source archive or a
single-branch checkout no longer needs an otherwise unrelated branch's Git
objects merely to read the window inventory. Other historical table names
retain the previous Git fallback. This change does not alter the sample,
features, splits, models or archived predictions.

Verification on 2026-12-03 (Australia/Sydney): the bytes match the historical
Git blob; the resulting DataFrame is identical; the local read succeeds with
the Git fallback disabled. Original raw-input caches are still required to
retrain the experiments.
