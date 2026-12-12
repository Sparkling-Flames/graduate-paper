"""Compare exact, overlapping and acoustically matched public ExtraSensory blocks."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "fixed_audio_learners_20261203"
sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import inputs, stem, UNITS
from audio_windows_20261202.run import summarize

BLOCK = 84
ANCHORS = np.array([0, 87, 173])
SHIFTS = (0, 1, 8, 16, 32, 48, 64, 85)
GRID = np.unique(np.r_[np.arange(0, 169, 8), ANCHORS])
CONDITIONS = [f"shift_{d}" for d in SHIFTS] + [
    "foreign_near", "foreign_middle", "foreign_far", "same_matched", "foreign_matched"]
MODELS = ["extra8", "extra128"]
SEEDS = range(1, 21)


def read_blocks(cache, raw_codes):
    samples = pd.read_csv(cache / "attoumi_sample.csv")
    bank = []
    for raw_record in raw_codes:
        row = samples.iloc[raw_record]
        file = cache / "attoumi_raw" / (stem(row.person, row.timestamp) + "_audio.dat")
        frames = pd.read_csv(file, header=None).dropna(axis=1).to_numpy()
        assert len(frames) >= ANCHORS[-1] + BLOCK and frames.shape[1] == 13
        bank.append([summarize(frames[start:start + BLOCK]) for start in range(ANCHORS[-1] + 1)])
    return np.array(bank)


def select_blocks(bank, record, donor, start, scale):
    reference = bank[record, start]
    same_d = np.sqrt(np.mean(((bank[record, GRID] - reference) / scale) ** 2, axis=1))
    foreign_d = np.sqrt(np.mean(((bank[donor, GRID] - reference) / scale) ** 2, axis=1))
    order = np.argsort(foreign_d, kind="stable")
    direction = 1 if start == 0 or (start == 87 and record % 2 == 0) else -1
    selected = [(record, start + direction * delta) for delta in SHIFTS]
    for rank in (0, len(order) // 2, -1):
        selected.append((donor, GRID[order[rank]]))
    possible = []
    for i in np.flatnonzero(np.abs(GRID - start) >= 85):
        for j in np.flatnonzero(np.maximum(same_d[i], foreign_d) <= 1.10 * np.minimum(same_d[i], foreign_d)):
            possible.append((max(same_d[i], foreign_d[j]), abs(same_d[i] - foreign_d[j]), GRID[i], GRID[j]))
    if possible:
        _, _, same_start, foreign_start = min(possible)
        selected.extend([(record, same_start), (donor, foreign_start)])
    else:
        selected.extend([(-1, -1), (-1, -1)])
    return selected


def forest_predictions(train_x, train_y, test_x, seed):
    model = ExtraTreesClassifier(n_estimators=128, criterion="entropy", class_weight="balanced",
                                max_features="sqrt", random_state=seed, n_jobs=1).fit(train_x, train_y)
    small = copy(model)
    small.n_estimators = 8
    small.estimators_ = model.estimators_[:8]
    return small.predict(test_x), model.predict(test_x)


def run(cache, jobs):
    print("Rebuilding the original features and partitions", flush=True)
    meta, acc, audio, latitude, test, plans = inputs(cache)
    index = pd.read_csv(OLD / "test_index.csv")
    target = meta.iloc[test]
    y, labels = pd.factorize(meta.label, sort=True)
    records, raw_codes = pd.factorize(target.record)
    np.testing.assert_array_equal(records, index.record)
    np.testing.assert_array_equal(y[test], index.class_id)
    np.testing.assert_array_equal(target.win, index.slot)
    np.testing.assert_array_equal(pd.factorize(target.person, sort=True)[0], index.person)
    assert np.array_equal(plans[0][1], ~plans[1][1])
    bank = read_blocks(cache, raw_codes)
    print("Read audio from all paired releases", flush=True)
    recinfo = index.drop_duplicates("record").set_index("record").sort_index()
    anchor_slot = 3 - index.groupby("record").slot.sum().to_numpy()
    peers = {}
    for _, pair in recinfo.groupby("pair"):
        a, b = pair.index
        assert pair.person.nunique() == pair.class_id.nunique() == pair.platform.nunique() == 1
        peers[a], peers[b] = b, a
    shape = (len(MODELS), len(UNITS), 3, len(SEEDS), len(CONDITIONS), len(test))
    output = np.full(shape, -1, dtype=np.int8)
    source_rows = []
    for rotation in range(3):
        for plan_id, (train, seen) in enumerate(plans):
            pos = np.flatnonzero(seen)
            target_records = np.unique(records[pos])
            train_audio = audio[train, (meta.win.to_numpy()[train] + rotation) % 3]
            train_keys = {tuple(row) for row in train_audio}
            train_recs = set(meta.record.iloc[train])
            scale = np.std(train_audio, axis=0)
            scale[scale == 0] = 1
            selected_audio = np.full((len(CONDITIONS), len(pos), 52), np.nan)
            for rec in target_records:
                donor = peers[rec]
                assert raw_codes[rec] in train_recs and raw_codes[donor] not in train_recs
                slot = (anchor_slot[rec] + rotation) % 3
                start = int(ANCHORS[slot])
                reference = bank[rec, start]
                training_row, = np.flatnonzero(meta.record.to_numpy()[train] == raw_codes[rec])
                np.testing.assert_array_equal(reference, train_audio[training_row])
                choices = select_blocks(bank, rec, donor, start, scale)
                for ci, (source, offset) in enumerate(choices):
                    distance, identical, overlap = np.nan, -1, -1
                    if source >= 0:
                        vector = bank[source, offset]
                        selected_audio[ci, records[pos] == rec] = vector
                        distance = np.sqrt(np.mean(((vector - reference) / scale) ** 2))
                        identical = int(tuple(vector) in train_keys)
                        overlap = max(0, BLOCK - abs(offset - start)) if source == rec else 0
                    source_rows.append((rotation, plan_id, rec, recinfo.at[rec, "person"], recinfo.at[rec, "class_id"],
                                        start, CONDITIONS[ci], source, offset, overlap, distance, identical))
            variants = selected_audio.reshape(-1, 52)
            valid = np.isfinite(variants).all(axis=1)
            for u, mode in enumerate(UNITS):
                train_x = np.column_stack([acc[mode][train], train_audio, latitude[train]])
                test_x = np.column_stack([np.tile(acc[mode][test[pos]], (len(CONDITIONS), 1)),
                                          variants, np.tile(latitude[test[pos]], len(CONDITIONS))])
                fitted = Parallel(n_jobs=jobs, prefer="threads")(
                    delayed(forest_predictions)(train_x, y[train], test_x[valid], seed) for seed in SEEDS)
                for k, two_models in enumerate(fitted):
                    for m, result in enumerate(two_models):
                        flat = np.full(len(variants), -1, np.int8)
                        flat[valid] = result
                        output[m, u, rotation, k][:, pos] = flat.reshape(len(CONDITIONS), -1)
            print(f"Scored rotation {rotation + 1}/3, training partition {plan_id + 1}/2", flush=True)
    for m, name in enumerate(MODELS):
        with np.load(OLD / (name + ".npz")) as previous:
            np.testing.assert_array_equal(output[m, :, :, :, 0], previous["predictions"][:, :, :, 0, 0])
    assert np.all(output[..., :-2, :] >= 0)
    assert np.array_equal(output[..., -2, :] == -1, output[..., -1, :] == -1)
    provenance = pd.DataFrame(source_rows, columns=["rotation", "training_partition", "record", "person", "class_id",
        "reference_start", "condition", "donor_record", "donor_start", "shared_frames", "distance", "exact_in_train"])
    provenance.to_csv(HERE / "audio_pairs.csv", index=False, float_format="%.10g")
    np.savez_compressed(HERE / "predictions.npz", predictions=output, models=MODELS, units=UNITS, truth=y[test],
                        seeds=list(SEEDS), conditions=CONDITIONS, person=index.person, record=records, labels=labels.to_numpy(dtype=str))
    print(f"Reproduced both archived exact-block conditions, {output[..., 0, :].size:,} predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache, args.jobs)
