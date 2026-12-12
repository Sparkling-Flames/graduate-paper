"""Follow the same predictions when both unit representations start right or wrong."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TRAIN_AUDIO = HERE.parent / "outer_audio_source_20261203"
TEST_AUDIO = HERE.parent / "fixed_audio_learners_20261203"


def compare(before, after, people):
    """Axes are unit, one or more paired repeat axes, and window."""
    native, common_g = before
    native_after, g_after = after
    repeats = tuple(range(native.ndim - 1))
    result = []
    for label, mask in (("both_wrong", ~native & ~common_g), ("both_right", native & common_g)):
        counts = pd.DataFrame({
            "person": people,
            "opportunities": mask.sum(axis=repeats),
            "native_only": (mask & native_after & ~g_after).sum(axis=repeats),
            "g_only": (mask & ~native_after & g_after).sum(axis=repeats),
            "both_correct_after": (mask & native_after & g_after).sum(axis=repeats),
        }).groupby("person").sum()
        supported = counts.loc[counts.opportunities > 0]
        total = supported.sum()
        difference = supported.native_only - supported.g_only
        native_rate = (total.both_correct_after + total.native_only) / total.opportunities
        g_rate = (total.both_correct_after + total.g_only) / total.opportunities
        result.append({
            "starting_state": label, **total.to_dict(),
            "native_correct_after_pct": 100 * native_rate,
            "g_correct_after_pct": 100 * g_rate,
            "gap_pp": 100 * (native_rate - g_rate),
            "people_with_comparison": len(supported),
            "people_native_ahead": int((difference > 0).sum()),
            "people_tied": int((difference == 0).sum()),
            "people_g_ahead": int((difference < 0).sum()),
        })
    return pd.DataFrame(result)


def training_audio():
    index = pd.read_csv(TRAIN_AUDIO / "inner_index.csv").sort_values(["fold", "position"])
    with np.load(TRAIN_AUDIO / "inner_predictions.npz") as archive:
        cells, modes = archive["cells"].tolist(), archive["modes"].tolist()
        truth, predictions = archive["truth"], archive["predictions"]
    np.testing.assert_array_equal(index.class_id, truth.ravel())
    seeds = predictions.shape[3]
    correct = predictions == truth[:, None, None, None, :]

    def hits(cell):
        matrix = correct[:, cells.index(cell)][:, [modes.index("native"), modes.index("common_g")]]
        return matrix.transpose(1, 2, 0, 3).reshape(2, seeds, -1)

    frames = []
    for anchor in ("same", "other"):
        frame = compare(hits(anchor + "_other"), hits(anchor + "_same"), index.person.to_numpy())
        frames.append(frame.assign(stage="change_training_audio", learner="extra8", training_action_source=anchor))
    return frames


def test_audio():
    frames = []
    for model in ("extra8", "extra128", "rbf", "rbf_by_platform"):
        with np.load(TEST_AUDIO / (model + ".npz")) as archive:
            correct = archive["predictions"] == archive["truth"]
            people = archive["person"]
        # Offsets 1 and 2 are each paired with the same offset-0 test prediction.
        for ci, source in enumerate(("same", "other")):
            hits = correct[:, :, :, ci]
            frame = compare(hits[:, :, :, 1:], hits[:, :, :, 0:1], people)
            frames.append(frame.assign(stage="change_test_audio", learner=model, training_action_source=source))
    return frames


if __name__ == "__main__":
    results = pd.concat(training_audio() + test_audio(), ignore_index=True)
    keys = ["stage", "learner", "training_action_source", "starting_state"]
    results = results.set_index(keys)
    results.to_csv(HERE / "paired_error_summary.csv", float_format="%.8f")
    print(results[["native_correct_after_pct", "g_correct_after_pct", "gap_pp",
                   "people_with_comparison", "people_native_ahead"]].round(2).to_string())
