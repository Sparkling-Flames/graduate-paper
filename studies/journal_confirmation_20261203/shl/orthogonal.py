"""Orthogonally vary the fast training observation and real Wi-Fi source.

See orthogonal_protocol.md. Raw identifiers remain in cache and are never written
to result files. Run with explicit --repo, --cache and --out paths.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def configure(repo, cache, out):
    global CACHE, OUT, SOURCE, NAMES, SEEDS, paired, prepare, predict_seeds, score, reference_verify, challenge
    CACHE, OUT = Path(cache).resolve(), Path(out).resolve()
    SOURCE = Path(repo).resolve() / "studies" / "imu_next" / "shl_natural_context_20261203"
    assert (SOURCE / "sources.py").is_file(), SOURCE
    sys.path.insert(0, str(SOURCE))
    from experiment import NAMES, SEEDS, paired, prepare, predict_seeds, score
    from reference_check import verify as reference_verify
    from sources import challenge


def matched_indices(meta):
    """Exact repository matched.py selection, copied without model fitting."""
    y = meta.label.to_numpy(dtype=int)
    triples = []
    rng = np.random.default_rng(1203)
    for _, g in meta.groupby("session"):
        time = g.set_index("second")
        seconds = g.second.to_numpy()
        a = time.index.get_indexer(seconds - 1)
        b = time.index.get_indexer(seconds + 1)
        for i in np.flatnonzero((a >= 0) & (b >= 0)):
            l, t, r = g.index.to_numpy()[[a[i], i, b[i]]]
            if not y[l] == y[t] == y[r]:
                continue
            left = meta.donor.at[l] == meta.donor.at[t]
            right = meta.donor.at[r] == meta.donor.at[t]
            if left == right:
                continue
            triples.append((l, t, r) if left else (r, t, l))
    keep, used = [], set()
    for t in rng.permutation(np.array(triples)):
        keys = set(zip(meta.session.iloc[t], meta.donor.iloc[t]))
        if keys & used:
            continue
        used.update(keys)
        keep.append(t)
    return np.asarray(keep).T


def load_data():
    meta_path = CACHE / "private_meta.pkl"
    x_path = CACHE / "private_features.npy"
    coverage_path = CACHE / "private_coverage.json"
    if meta_path.exists() and x_path.exists() and coverage_path.exists():
        pd.DataFrame(json.loads(coverage_path.read_text()), columns=["session", "label_seconds", "mapped_seconds", "usable"]).to_csv(OUT / "raw_coverage.csv", index=False)
        return pd.read_pickle(meta_path), np.load(x_path)
    meta, x, coverage = challenge(CACHE)
    meta.label = meta.label.astype(int)
    contexts = []
    reference_verify(CACHE, "radio", contexts)
    values = pd.concat(contexts).reindex(pd.MultiIndex.from_frame(meta[["session", "second"]]))
    assert not values.isna().any().any()
    np.testing.assert_array_equal(values.BSSID.to_numpy(), ("V:" + meta.wifi).to_numpy())
    meta[list(values.columns)] = values.to_numpy()
    meta.to_pickle(meta_path)
    np.save(x_path, x)
    coverage_path.write_text(json.dumps(coverage))
    pd.DataFrame(coverage, columns=["session", "label_seconds", "mapped_seconds", "usable"]).to_csv(OUT / "raw_coverage.csv", index=False)
    return meta, x


def payload_keys():
    """Exact sets of all AP payloads per rounded epoch; no identifiers exported."""
    rows = defaultdict(list)
    logged_times = defaultdict(list)
    with ZipFile(CACHE / "val.zip") as z, z.open("WiFi.txt") as f:
        for line in f:
            if not line.strip(b"\x00\r\n"):
                continue
            fields = line.decode().rstrip("\r\n").split(";")
            assert (len(fields) - 4) % 5 == 0
            ms = int(fields[0])
            second = int(np.rint(ms / 1000))
            logged_times[second].append(ms)
            rows[second].extend(tuple(fields[j:j + 5]) for j in range(4, len(fields), 5))
    payload = {s: tuple(sorted(set(v))) for s, v in rows.items()}
    return payload, logged_times


def exposure_summary(meta, x, found, groups, bg, target, six):
    anchors = found.anchor.to_numpy()[groups]
    same = anchors.ravel()
    other = anchors[:, ::-1].ravel()
    sec = meta.second.to_numpy()
    donor = meta.donor.to_numpy().astype(int)
    y = meta.label.to_numpy()
    assert np.array_equal(y[same], y[other]) and np.array_equal(y[same], y[target])
    payload, logged_times = payload_keys()
    stats = []
    for name, left, right in (("main_same_anchor", target, same), ("main_other_anchor", target, other)):
        raw_equal = np.array([payload[int(a)] == payload[int(b)] for a, b in zip(donor[left], donor[right])])
        one_equal = meta.wifi.to_numpy()[left] == meta.wifi.to_numpy()[right]
        six_equal = (meta[six].to_numpy()[left] == meta[six].to_numpy()[right]).all(axis=1)
        stats.append((name, len(left), int((donor[left] == donor[right]).sum()), int(raw_equal.sum()), int(one_equal.sum()), int(six_equal.sum())))
    msame, mt, mother = matched_indices(meta)
    expected = pd.read_csv(SOURCE / "radio" / "matched_support.csv")
    np.testing.assert_array_equal(y[mt], expected.label)
    np.testing.assert_array_equal(sec[msame] < sec[mt], expected.same_is_earlier)
    raw_equal = np.array([payload[int(a)] == payload[int(b)] for a, b in zip(donor[mt], donor[mother])])
    one_equal = meta.wifi.to_numpy()[mt] == meta.wifi.to_numpy()[mother]
    six_equal = (meta[six].to_numpy()[mt] == meta[six].to_numpy()[mother]).all(axis=1)
    stats.append(("equidistant_other_anchor", len(mt), int((donor[mt] == donor[mother]).sum()), int(raw_equal.sum()), int(one_equal.sum()), int(six_equal.sum())))
    pd.DataFrame(stats, columns=["comparison", "targets", "same_source", "same_full_ap_payload", "same_prefix", "same_six_fields"]).to_csv(OUT / "input_identity.csv", index=False)
    support = pd.DataFrame({
        "session": meta.session.to_numpy()[target], "label": y[target],
        "pair": np.repeat(np.arange(len(groups)), 2),
        "target_source_age_s": sec[target] - donor[target],
        "same_anchor_gap_s": abs(sec[target] - sec[same]),
        "other_anchor_gap_s": abs(sec[target] - sec[other]),
        "same_anchor_source_age_s": sec[same] - donor[same],
        "other_anchor_source_age_s": sec[other] - donor[other],
        "one_field_changes_when_swapped": meta.wifi.to_numpy()[same] != meta.wifi.to_numpy()[other],
        "six_fields_change_when_swapped": (meta[six].to_numpy()[same] != meta[six].to_numpy()[other]).any(axis=1),
    })
    support.to_csv(OUT / "target_support.csv", index=False)
    # Collection/filter support and log-time interpretation.
    audit = {
        "usable_seconds": len(meta), "unique_donor_updates": int(meta.groupby(["session", "donor"]).ngroups),
        "future_source_usable_seconds": int((sec - donor < 0).sum()),
        "future_source_target_seconds": int((sec[target] - donor[target] < 0).sum()),
        "future_source_anchor_seconds": int((sec[same] - donor[same] < 0).sum()),
        "future_source_background_seconds": int((sec[bg] - donor[bg] < 0).sum()),
        "equidistant_targets": len(mt),
        "equidistant_source_age_counts": pd.Series(sec[mt] - donor[mt]).value_counts().sort_index().to_dict(),
        "wifi_logged_rounded_seconds": len(logged_times),
        "wifi_rounded_seconds_with_multiple_rows": sum(len(v) > 1 for v in logged_times.values()),
        "main_pairs": len(groups), "background_rows": len(bg),
        "train_rows_per_arm": len(bg) + len(groups),
        "targets": len(target),
    }
    (OUT / "source_audit.json").write_text(json.dumps(audit, indent=2, default=int))
    support.groupby(["session", "label"]).size().rename("targets").to_csv(OUT / "class_support.csv")
    train_rows = []
    for arm in range(2):
        train = np.r_[bg, anchors[:, arm]]
        for label, count in pd.Series(y[train]).value_counts().sort_index().items():
            train_rows.append((arm, int(label), int(count)))
    pd.DataFrame(train_rows, columns=["arm", "label", "train_rows"]).to_csv(OUT / "training_labels.csv", index=False)
    return support


def run():
    OUT.mkdir(exist_ok=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "base_reviewed_commit": "0e2588034982ef5a81ad232a0d00b74a02bcce4a", "seeds": list(SEEDS),
                "source_sha256": {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in ("sources.py", "experiment.py", "reference_check.py")},
                "protocol_sha256": hashlib.sha256((HERE / "orthogonal_protocol.md").read_bytes()).hexdigest()}
    (OUT / "runtime.json").write_text(json.dumps(versions, indent=2))
    meta, x = load_data()
    six = ["SSID_high", "SSID_low", "Capabilities", "Capabilities_low", "BSSID", "BSSID_low"]
    assert set(six).issubset(meta.columns), list(meta.columns)
    y = meta.label.to_numpy(dtype=int)
    found, groups, bg = prepare(meta, 2)
    anchors = found.anchor.to_numpy()[groups]
    target = found.target.to_numpy()[groups].ravel()
    side = np.tile([0, 1], len(groups))
    labels = np.unique(y[target])
    support = exposure_summary(meta, x, found, groups, bg, target, six)
    print("Data reconstructed", len(meta), "pairs", len(groups), "background", len(bg), flush=True)

    # Baseline ordinary paired model first, under the current runtime.
    t0, baseline = paired(meta, x, y, found, groups, bg, [])
    np.testing.assert_array_equal(t0, target)
    with np.load(SOURCE / "radio" / "paired_predictions.npz") as old:
        np.testing.assert_array_equal(old["truth"], y[target])
        archived = old["predictions"]
    baseline_rows = []
    for w, mode, exposure in np.ndindex(2, 3, 2):
        new_score = np.mean([score(y[target], p, labels) for p in baseline[w, mode, exposure]])
        old_score = np.mean([score(y[target], p, labels) for p in archived[w, mode, exposure]])
        baseline_rows.append((w, NAMES[mode], ("same", "other")[exposure], old_score, new_score,
                              new_score - old_score, int((baseline[w, mode, exposure] != archived[w, mode, exposure]).sum())))
    pd.DataFrame(baseline_rows, columns=["wifi", "representation", "exposure", "archived_f1", "current_f1", "difference_pp", "changed_seed_target_predictions"]).to_csv(OUT / "baseline_replay.csv", index=False)
    np.savez_compressed(OUT / "baseline_predictions.npz", truth=y[target], predictions=baseline)
    print("Baseline changed predictions", int((baseline != archived).sum()), flush=True)

    all_predictions = []
    dimensions = []
    # Stable dictionary from eligible training anchors, never target rows.
    pool = np.unique(np.r_[bg, anchors.ravel()])
    assert set(pool).isdisjoint(set(target))
    for field_name, columns in (("prefix", ["wifi"]), ("six", six)):
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        enc.fit(meta.iloc[pool][columns])
        encoded = enc.transform(meta[columns])
        p = np.full((3, 2, 2, len(SEEDS), len(target)), -1, dtype=np.int8)
        for arm in range(2):
            train = np.r_[bg, anchors[:, arm]]
            near = side == arm
            for swap in range(2):
                context_rows = np.r_[bg, anchors[:, arm ^ swap]]
                np.testing.assert_array_equal(y[train], y[context_rows])
                for mode in range(3):
                    train_x = np.column_stack([x[train, mode], encoded[context_rows]])
                    test_x = np.column_stack([x[target, mode], encoded[target]])
                    pred = predict_seeds(train_x, y[train], test_x)
                    p[mode, 0, swap][:, near] = pred[:, near]
                    p[mode, 1, 1 ^ swap][:, ~near] = pred[:, ~near]
                dimensions.append((field_name, arm, swap, len(train), len(columns), encoded.shape[1], encoded.shape[1] + x.shape[2], int(np.sqrt(encoded.shape[1] + x.shape[2]))))
        assert p.min() >= 0
        all_predictions.append(p)
        print("Crossed", field_name, "encoded columns", encoded.shape[1], flush=True)
    predictions = np.array(all_predictions)
    np.savez_compressed(OUT / "orthogonal_predictions.npz", truth=y[target], predictions=predictions)
    pd.DataFrame(dimensions, columns=["wifi_fields", "arm", "swap_wifi", "train_rows", "source_fields", "onehot_columns", "input_columns", "max_features_sqrt"]).to_csv(OUT / "information_budget.csv", index=False)
    cells = []
    for fields, mode, fast, slow in np.ndindex(predictions.shape[:4]):
        values = [score(y[target], z, labels) for z in predictions[fields, mode, fast, slow]]
        cells.append((("prefix", "six")[fields], NAMES[mode], ("same", "other")[fast], ("same", "other")[slow], float(np.mean(values)), float(np.std(values, ddof=1))))
    cells = pd.DataFrame(cells, columns=["wifi_fields", "representation", "gps_anchor", "wifi_source", "f1_pct", "algorithm_seed_sd_pp"])
    cells.to_csv(OUT / "cells.csv", index=False)
    wide = cells.pivot(index=["wifi_fields", "gps_anchor", "wifi_source"], columns="representation", values="f1_pct")
    wide["rms_minus_published"] = wide.rms - wide.published
    wide["converted_minus_published"] = wide.converted - wide.published
    wide.to_csv(OUT / "rank_effects.csv")
    effects = []
    for fields in ("prefix", "six"):
        for fast in ("same", "other"):
            same = wide.loc[(fields, fast, "same")]
            other = wide.loc[(fields, fast, "other")]
            effects.append((fields, fast, same.published - other.published, same.rms - other.rms,
                            same.rms_minus_published - other.rms_minus_published))
    pd.DataFrame(effects, columns=["wifi_fields", "gps_anchor", "published_wifi_same_minus_other_pp", "rms_wifi_same_minus_other_pp", "wifi_effect_on_rms_gain_pp"]).to_csv(OUT / "wifi_only_effects.csv", index=False)
    # Fixed-model score deletion diagnostic; no refitting or inferential claims.
    loo = []
    for session in support.session.unique():
        keep = support.session.ne(session).to_numpy()
        cls = np.unique(y[target][keep])
        for fields, fast, slow in np.ndindex(2, 2, 2):
            f = [np.mean([score(y[target][keep], z[keep], cls) for z in predictions[fields, m, fast, slow]]) for m in (0, 2)]
            loo.append((session, ("prefix", "six")[fields], ("same", "other")[fast], ("same", "other")[slow], f[0], f[1], f[1] - f[0], int(keep.sum())))
    pd.DataFrame(loo, columns=["omitted_day", "wifi_fields", "gps_anchor", "wifi_source", "published", "rms", "rms_minus_published", "targets"]).to_csv(OUT / "omit_day_scores.csv", index=False)
    print(wide.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure(args.repo, args.cache, args.out)
    with threadpool_limits(limits=1):
        run()
