"""Trace each of the author's six fields through its own ffill/bfill.

This is a source-support audit only; no additional model selection or fit.
"""
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import sys

import numpy as np
import pandas as pd



def category(value):
    if isinstance(value, list):
        return "V:" + "|".join(value)
    return "M:" if pd.isna(value) else "V:" + str(value)


def run(repo, cache, out):
    CACHE, OUT = cache.resolve(), out.resolve()
    source = repo.resolve() / "studies" / "imu_next" / "shl_natural_context_20261203"
    sys.path.insert(0, str(source))
    from experiment import prepare
    from reference_check import read_functions
    original = read_functions(CACHE)
    columns = ["epoch_time", "i1", "i2", "unknown", "BSSID", "SSID", "RSSI", "freq", "Capabilities"]
    rows = []
    with ZipFile(CACHE / "val.zip") as z:
        label = pd.read_csv(z.open("Label.txt"), sep=r"\s+", header=None, names=["epoch_time", "label"])
        with z.open("WiFi.txt") as f:
            for line in f:
                if not line.strip(b"\x00\r\n"):
                    continue
                fields = line.decode().rstrip("\r\n").split(";")
                rows.extend(fields[:4] + fields[i:i + 5] for i in range(4, len(fields), 5))
    ap = pd.DataFrame(rows, columns=columns)
    for column in ["epoch_time", "i1", "i2", "unknown", "RSSI", "freq"]:
        ap[column] = pd.to_numeric(ap[column])
    ap["epoch_time_id"] = ap.epoch_time.round(-3)
    raw = original["create_wifi_features"](ap)
    fields = [c for c in raw.columns if c != "epoch_time_id"]
    tokens = raw.copy()
    for col in fields:
        tokens[col] = raw.epoch_time_id.where(raw[col].notna())
    donor = original["fillna_agg_by_label"](tokens, label)
    donor.index = donor.epoch_time_id.astype("int64") // 1000
    donor = donor[fields] / 1000
    meta = pd.read_pickle(CACHE / "private_meta.pkl")
    aligned = donor.reindex(meta.second).reset_index(drop=True)
    raw.index = raw.epoch_time_id.astype("int64") // 1000
    # Provenance mapping exactly regenerates each published field on every usable row.
    for col in fields:
        reconstructed = aligned[col].map(raw[col].map(category)).fillna("M:")
        np.testing.assert_array_equal(reconstructed, meta[col])
    found, groups, bg = prepare(meta, 2)
    anchor = found.anchor.to_numpy()[groups].ravel()
    target = found.target.to_numpy()[groups].ravel()
    seconds = meta.second.to_numpy()
    age = seconds[:, None] - aligned.to_numpy()
    pair_difference = meta[fields].to_numpy()[anchor] != meta[fields].to_numpy()[target]
    source_difference = aligned.to_numpy()[anchor] != aligned.to_numpy()[target]
    both_missing = np.isnan(aligned.to_numpy()[anchor]) & np.isnan(aligned.to_numpy()[target])
    source_difference &= ~both_missing
    result = []
    for cohort, take in (("all_usable", np.arange(len(meta))), ("targets", target), ("anchors", anchor), ("background", bg)):
        for j, field in enumerate(fields):
            a = age[take, j]
            valid = np.isfinite(a)
            result.append((cohort, field, len(take), int(valid.sum()), int((a[valid] < 0).sum()), int((abs(a[valid]) > 30).sum()),
                           int((seconds[take][valid] // 86400 != aligned.to_numpy()[take, j][valid] // 86400).sum()),
                           float(np.nanmin(a)), float(np.nanmedian(a)), float(np.nanmax(a))))
    pd.DataFrame(result, columns=["cohort", "field", "rows", "source_known", "future_source", "absolute_age_over_30s", "different_utc_day", "min_age_s", "median_age_s", "max_age_s"]).to_csv(OUT / "field_time_support.csv", index=False)
    pd.DataFrame({"field": fields, "anchor_target_value_differences": pair_difference.sum(axis=0),
                  "anchor_target_source_differences": source_difference.sum(axis=0)}).to_csv(OUT / "field_disagreement.csv", index=False)
    summary = {"main_target_anchor_any_field_value_different": int(pair_difference.any(axis=1).sum()),
               "main_target_anchor_any_field_source_different": int(source_difference.any(axis=1).sum()),
               "target_any_future_field": int((age[target] < 0).any(axis=1).sum()),
               "target_any_field_age_over_30s": int((abs(age[target]) > 30).any(axis=1).sum()),
               "target_all_fields_present_past_within30s": int((np.isfinite(age[target]) & (age[target] >= 0) & (age[target] <= 30)).all(axis=1).sum()),
               "all_usable_field_values_reconstructed": int(len(meta) * len(fields))}
    (OUT / "field_source_audit.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.cache, args.out)
