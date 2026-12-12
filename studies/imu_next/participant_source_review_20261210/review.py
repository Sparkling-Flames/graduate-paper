"""Summarize source effects by participant and activity from archived predictions."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TRAIN_AUDIO = HERE.parent / "outer_audio_source_20261203"
TEST_AUDIO = HERE.parent / "fixed_audio_learners_20261203"
OUTER = HERE.parent / "outer_record_choice_20261203"
MODES = ["native", "common_g", "rms"]
CELLS = ["same_same", "same_other", "other_same", "other_other"]
KEY = ["person", "class_id", "record", "window"]


def training_counts():
    index = pd.read_csv(TRAIN_AUDIO / "inner_index.csv").sort_values(["fold", "position"])
    with np.load(TRAIN_AUDIO / "inner_predictions.npz") as data:
        predictions, truth = data["predictions"], data["truth"]
        np.testing.assert_array_equal(data["modes"], MODES)
        np.testing.assert_array_equal(data["cells"], CELLS)
    folds, _, _, seeds, positions = predictions.shape
    np.testing.assert_array_equal(index["fold"], np.repeat(np.arange(folds), positions))
    np.testing.assert_array_equal(index["position"], np.tile(np.arange(positions), folds))
    np.testing.assert_array_equal(index["class_id"], truth.ravel())
    counts = (predictions == truth[:, None, None, None, :]).sum(axis=3)
    columns = []
    for ci, cell in enumerate(CELLS):
        for mi, mode in enumerate(MODES):
            col = f"{cell}_{mode}"
            index[col] = counts[:, ci, mi, :].ravel()
            columns.append(col)
    grouped = index.groupby(KEY)
    assert grouped.size().eq(2).all()
    return grouped[columns].sum().reset_index(), 2 * seeds


def paired_gaps(rows, anchor, first, second):
    out = rows[KEY].copy()
    for audio in ("same", "other"):
        prefix = f"{anchor}_{audio}_"
        out[audio] = rows[prefix + first] - rows[prefix + second]
    out["shift"] = out["same"] - out["other"]
    return out


def summarize_groups(counts, predictions_per_window, labels):
    frames = []
    for anchor in ("same", "other"):
        for first, second in combinations(MODES, 2):
            gaps = paired_gaps(counts, anchor, first, second)
            for group in ("person", "class_id"):
                grouped = gaps.groupby(group)
                windows = grouped.size()
                scores = grouped[["same", "other", "shift"]].sum()
                scores = scores.mul(100).div(windows * predictions_per_window, axis=0)
                scores.columns = ["same_audio_gap_pp", "other_audio_gap_pp", "shift_pp"]
                scores["windows"] = windows
                scores["group"] = scores.index if group == "person" else labels[scores.index]
                frames.append(scores.assign(group_type=group, anchor=anchor, first=first, second=second))
    return pd.concat(frames, ignore_index=True)


def overlapping_windows(counts, train_denominator, outer_index):
    links = pd.read_csv(TRAIN_AUDIO / "cohort_links.csv")
    links = outer_index[KEY + ["outer_position"]].merge(links, on="outer_position", validate="one_to_one")
    joined = counts.merge(links, on=KEY, validate="one_to_one", how="left")
    assert joined.fixed_audio_role.notna().all()
    paired = joined.loc[joined.fixed_audio_role.eq("test")].copy()
    pos = paired.fixed_audio_test_position.to_numpy(dtype=int)
    test_index = pd.read_csv(TEST_AUDIO / "test_index.csv").iloc[pos]
    np.testing.assert_array_equal(test_index.slot, paired.window)
    np.testing.assert_array_equal(test_index.class_id, paired.class_id)
    for key in ("person", "record"):
        identities = pd.DataFrame({"training": paired[key].to_numpy(), "test": test_index[key].to_numpy()})
        identities = identities.drop_duplicates()
        assert identities.training.is_unique and identities.test.is_unique
    with np.load(TEST_AUDIO / "extra8.npz") as data:
        np.testing.assert_array_equal(data["truth"][pos], paired.class_id)
        predictions = data["predictions"][..., pos]
    # Archive axes: unit, test-block rotation, seed, training source, test-block offset, window.
    rotations, seeds = predictions.shape[1:3]
    correct = (predictions == paired.class_id.to_numpy()).sum(axis=(1, 2))
    relative = correct[0] - correct[1]
    reference_effect = 2 * relative[:, 0] - relative[:, 1] - relative[:, 2]
    paired["test_same"] = reference_effect[0]
    paired["test_adjusted"] = reference_effect[0] - reference_effect[1]
    for anchor in ("same", "other"):
        paired[f"train_{anchor}"] = paired_gaps(paired, anchor, "native", "common_g")["shift"]
    grouped = paired.groupby("person")
    out = grouped.size().rename("windows").to_frame()
    for col in ("train_same", "train_other", "test_same", "test_adjusted"):
        denominator = train_denominator if col.startswith("train") else 2 * rotations * seeds
        out[col + "_pp"] = 100 * grouped[col].sum() / (out.windows * denominator)
    return out


def held_out_people(outer_index, truth, predictions):
    choices = pd.read_csv(TRAIN_AUDIO / "choices.csv").set_index(["fold", "cell"]).choice
    archive = pd.read_csv(TRAIN_AUDIO / "outer_policy.csv").set_index("policy")
    decisions = pd.DataFrame({"person": outer_index.person})
    seeds = predictions.shape[1]
    for cell in CELLS:
        hits = np.zeros(len(truth), dtype=int)
        for fold, positions in outer_index.groupby("outer_fold").groups.items():
            mode = MODES.index(choices.at[(fold, cell)])
            hits[positions] = (predictions[mode][:, positions] == truth[positions]).sum(axis=0)
        decisions[cell] = hits
        np.testing.assert_allclose(hits.sum() / seeds, archive.at[cell, "mean_correct_windows"])
    grouped = decisions.groupby("person")
    totals = grouped[CELLS].sum()
    out = grouped.size().rename("windows").to_frame()
    for anchor in ("same", "other"):
        advantage = totals[anchor + "_other"] - totals[anchor + "_same"]
        out[f"{anchor}_anchor_other_audio_gain_pp"] = 100 * advantage / (seeds * out.windows)
    return out


if __name__ == "__main__":
    counts, denominator = training_counts()
    outer = pd.read_csv(OUTER / "test_index.csv").reset_index(names="outer_position")
    with np.load(OUTER / "outer_predictions.npz") as archive:
        truth, predictions, labels = (archive[k] for k in ("truth", "predictions", "label_names"))
    np.testing.assert_array_equal(truth, outer.class_id)
    groups = summarize_groups(counts, denominator, labels)
    overlap = overlapping_windows(counts, denominator, outer)
    held_out = held_out_people(outer, truth, predictions)
    print(f"Training comparison: {len(counts)} unique windows, {counts.person.nunique()} people")
    print(f"Train/test overlap: {overlap.windows.sum()} unique windows, {len(overlap)} people")
    print(f"Held-out recordings: {held_out.windows.sum()} unique windows, {len(held_out)} people")
    groups.to_csv(HERE / "training_by_group.csv", index=False, float_format="%.8f")
    overlap.to_csv(HERE / "overlap_by_person.csv", float_format="%.8f")
    held_out.to_csv(HERE / "held_out_by_person.csv", float_format="%.8f")
