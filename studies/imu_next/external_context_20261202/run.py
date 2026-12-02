"""External recording/context swap on actual MotionSense and DAGHAR representations."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_20261202"))
from review import feature_function, fit_predict, swap_sets

G = 9.80665


def attitude_summary(angles):
    channels = np.column_stack((np.sin(angles), np.cos(angles)))
    return np.concatenate([f(channels, axis=0) for f in (np.mean, np.std, np.min, np.max)])


def inputs(data):
    fn = feature_function(data / "ExtraSensory_intake")
    columns = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    keys = ["csv", "window", "user", "activity code"]
    with ZipFile(data / "DAGHAR_standardized_v2.zip") as z:
        tables = [pd.read_csv(z.open(f"standardized_view/MotionSense/{s}.csv"), usecols=columns + keys)
                  for s in ("train", "validation", "test")]
    table = pd.concat(tables, ignore_index=True)
    assert not table.duplicated(["csv", "window"]).any()
    frames = {k: [] for k in ("raw_g", "dag_si", "dag_g", "prefix", "local")}
    meta, matches = [], []
    with ZipFile(data / "MotionSense_A_DeviceMotion.zip") as z:
        for rid, (name, record) in enumerate(table.groupby("csv", sort=True)):
            assert record.user.nunique() == record["activity code"].nunique() == 1
            selected = []
            for w in sorted(record.window):
                if (not selected and w >= 2) or (selected and w >= selected[-1] + 2):
                    selected.append(w)
                    if len(selected) == 3:
                        break
            if len(selected) != 3:
                continue
            raw = pd.read_csv(z.open("A_DeviceMotion_data/" + name))
            raw_cols = [s + "." + a for s in ("userAcceleration", "rotationRate") for a in "xyz"]
            motion = resample_poly(raw[raw_cols].to_numpy(), 2, 5, axis=0, padtype="mean")
            attitude = raw[["attitude.roll", "attitude.pitch", "attitude.yaw"]].to_numpy()
            anchor = attitude_summary(attitude[:150])
            rows = record.set_index("window").loc[selected]
            published = rows[columns].to_numpy().reshape(3, 6, 60).transpose(0, 2, 1)
            indices = np.asarray(selected)[:, None] * 60 + np.arange(60)
            native = motion[indices]
            mismatch = np.max(np.abs(native[:, :, 3:] - published[:, :, 3:]))
            assert mismatch < 1e-5, (name, mismatch)
            for slot, w in enumerate(selected):
                local = attitude[150*w:150*(w+1)]
                assert len(local) == 150
                delta = native[slot, :, :3] - published[slot, :, :3] / G
                matches.append((rid, int(w), np.sqrt(np.mean(delta**2)),
                                np.max(np.abs(delta)), mismatch))
                frames["prefix"].append(anchor)
                frames["local"].append(attitude_summary(local))
                for key, signal in (("raw_g", native[slot, :, :3]),
                                    ("dag_si", published[slot, :, :3]),
                                    ("dag_g", published[slot, :, :3] / G)):
                    stats = fn(pd.DataFrame(signal, columns=list("XYZ")), 0, 60).to_numpy().ravel()
                    assert stats.shape == (66,) and np.isfinite(stats).all(), (name, w, key)
                    frames[key].append(stats)
                meta.append((rid, name, int(record.user.iloc[0]), int(record["activity code"].iloc[0]), slot, int(w)))
    meta = pd.DataFrame(meta, columns=["record", "record_file", "person", "label", "win", "release_window"])
    meta["platform"] = meta.person % 2
    arrays = {k: np.stack(v) for k, v in frames.items()}
    assert set(np.unique(meta.label)) == set(range(6))
    audit = pd.DataFrame(matches, columns=["record", "window", "acc_rmse_g", "acc_max_abs_g",
                                           "record_max_gyro_diff_rad_s"])
    return meta, arrays, table.csv.nunique(), audit


def run(data, pure_scale=False, exclude_alias_pair=False):
    meta, features, original_records, audit = inputs(data)
    audit.to_csv(HERE / "source_alignment.csv", index=False)
    tag = ("scale_only_" if pure_scale else "") + ("alias_refit_" if exclude_alias_pair else "")
    test, plans = swap_sets(meta)
    if exclude_alias_pair:
        aliases = pd.read_csv(HERE / "matching_public_raw_files.csv")
        excluded = meta.record_file.isin(pd.concat([aliases["first"], aliases["second"]])).to_numpy()
        keep = ~excluded[test]
        assert excluded.sum() == 6 and (~keep).sum() == 4
        test = test[keep]
        plans = [(train[~excluded[train]], seen[keep]) for train, seen in plans]
        assert all(len(train) == 296 for train, _ in plans)
    shared = np.intersect1d(plans[0][0], plans[1][0])
    anchors = [meta.loc[np.setdiff1d(train, shared)].sort_values(["person", "label"]) for train, _ in plans]
    cols = ["person", "label", "win"]
    pd.testing.assert_frame_equal(anchors[0][cols].reset_index(drop=True), anchors[1][cols].reset_index(drop=True))
    assert len(anchors[0])*4 == len(test)
    ids = [anchor.index.to_numpy() for anchor in anchors]
    y = meta.label.to_numpy()
    records = meta.record.to_numpy()[test]
    truth = y[test]
    people, which = np.unique(meta.person.to_numpy()[test], return_inverse=True)
    weights = np.random.default_rng(2718).multinomial(len(people), np.full(len(people), 1/len(people)), 2000)
    output, stored, boot = [], {}, {}
    conditions = [("prefix", False), ("prefix", True)]
    if not pure_scale:
        conditions.append(("local", False))
    labels = np.arange(6)

    def report(seed, mirror, rep, context, same_acc, same_ctx, pred):
        score = f1_score(truth, pred, average="macro", labels=labels, zero_division=0)
        output.append((seed, mirror, rep, context, same_acc, same_ctx, score))
        key = (str(mirror), rep, context, str(same_acc), str(same_ctx))
        stored.setdefault(key, []).append(pred.astype(np.int8))
        flat = which*len(labels)
        def counts(x):
            return np.bincount(x, minlength=len(people)*len(labels)).reshape(len(people), len(labels))
        tp = counts((flat+truth)[truth == pred])
        den = counts(flat+truth) + counts(flat+pred)
        np.testing.assert_allclose((2*tp.sum(axis=0)/den.sum(axis=0)).mean(), score)
        bden = weights @ den
        f1 = np.divide(2*(weights @ tp), bden, out=np.zeros_like(bden, dtype=float), where=bden > 0)
        boot[key] = boot.get(key, 0) + f1.mean(axis=1) / 20

    for mirror in (0, 1):
        dag = (meta.person.to_numpy() % 2 == mirror)[:, None]
        for rep, converted in (("mixed", "dag_si"), ("common_g", "dag_g")):
            g_source = "dag_g" if pure_scale else "raw_g"
            acc = np.where(dag, features[converted], features[g_source])
            for kind, cross in conditions:
                context = features[kind].copy()
                if cross:
                    for src, dst in (ids, ids[::-1]):
                        context[dst] = features[kind][src]
                x = np.column_stack((acc, context))
                for seed in range(1, 21):
                    pred = np.empty((2, len(test)), int)
                    for train, seen in plans:
                        output_y = fit_predict(x, y, train, test, seed)
                        pred[0, seen] = output_y[seen]
                        pred[1, ~seen] = output_y[~seen]
                    for i, p in enumerate(pred):
                        same = (i == 0)
                        report(seed, mirror, rep, kind, same, same != cross, p)
    for seed in (() if pure_scale else range(1, 21)):
        joined = np.empty((2, len(test)), int)
        for train, seen in plans:
            p = fit_predict(features["prefix"], y, train, test, seed)
            joined[0, seen] = p[seen]
            joined[1, ~seen] = p[~seen]
        for i, p in enumerate(joined):
            report(seed, -1, "context_only", "prefix", i == 0, i == 0, p)
    scores = pd.DataFrame(output, columns=["seed", "si_person_parity", "unit", "context",
                                          "same_acc", "same_context", "macro_f1"])
    group = ["si_person_parity", "unit", "context", "same_acc", "same_context"]
    scores.to_csv(HERE / (tag + "scores.csv"), index=False, float_format="%.9f")
    scores.groupby(group).macro_f1.mean().to_csv(HERE / (tag + "summary.csv"), float_format="%.9f")
    np.savez_compressed(HERE / (tag + "predictions.npz"), truth=truth, person=meta.person.to_numpy()[test],
                        record=records, window=meta.release_window.to_numpy()[test],
                        **{"_".join(k): np.stack(v) for k, v in stored.items()})
    contrasts = []
    for same in ("False", "True"):
        mirror_effects = []
        for m in ("0", "1"):
            def gain(c):
                return (boot[m, "common_g", "prefix", same, c] -
                        boot[m, "mixed", "prefix", same, c])
            mirror_effects.append(gain("True") - gain("False"))
        for setting, effect in zip(("even_si", "odd_si", "mean_mirrors"),
                                   (*mirror_effects, np.mean(mirror_effects, axis=0))):
            contrasts.append((same, setting, *np.percentile(100*effect, [2.5, 97.5])))
    pd.DataFrame(contrasts, columns=["same_acc", "allocation", "low_pp", "high_pp"]).to_csv(
        HERE / (tag + "intervals.csv"), index=False, float_format="%.5f")
    counts = dict(archive_records=original_records, eligible_records=meta.record.nunique(),
                  eligible_people=meta.person.nunique(), pairs=len(ids[0]),
                  test_records=len(np.unique(records)), test_windows=len(test), test_people=len(people),
                  train_windows=len(plans[0][0]), background_windows=len(shared),
                  excluded_alias_files=2 if exclude_alias_pair else 0,
                  max_gyro_abs_diff=audit.record_max_gyro_diff_rad_s.max())
    print(counts, flush=True)
    pd.DataFrame([counts]).to_csv(HERE / (tag + "support.csv"), index=False)


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data", type=Path)
    args.add_argument("--pure-scale", action="store_true")
    args.add_argument("--exclude-alias-pair", action="store_true")
    options = args.parse_args()
    run(options.data, options.pure_scale, options.exclude_alias_pair)
