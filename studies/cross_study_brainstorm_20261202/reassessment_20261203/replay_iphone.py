"""Replay the fixed-audio tree on the iPhone inputs that the unit conversion leaves unchanged."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IMU = HERE.parents[1] / "imu_next"
sys.path.insert(0, str(IMU))
from fixed_train_audio_20261202.experiment import UNITS, fit_predict, inputs


def replay(cache):
    meta, acceleration, audio, latitude, test, plans = inputs(cache)
    labels, _ = pd.factorize(meta.label, sort=True)
    is_iphone = meta.platform.to_numpy() == "iphone"
    iphone = is_iphone[test]
    slots = meta.iloc[test].groupby("record").win
    anchor = (3 - slots.transform("sum")).to_numpy()
    sample = pd.read_csv(IMU / "fixed_audio_learners_20261203/test_index.csv")
    np.testing.assert_array_equal(sample.class_id, labels[test])
    np.testing.assert_array_equal(sample.platform, meta.platform.to_numpy()[test])
    assert iphone.sum() == 820

    with np.load(IMU / "fixed_audio_learners_20261203/extra8.npz") as saved:
        expected = saved["predictions"][:, :, 0]  # published seed 1
        np.testing.assert_array_equal(saved["truth"], labels[test])
    audit = []
    for plan, (train, shared) in enumerate(plans):
        changed = np.any(acceleration[UNITS[0]][train] != acceleration[UNITS[1]][train], axis=1)
        np.testing.assert_array_equal(changed, ~is_iphone[train])
        for rotation in range(3):
            train_audio = audio[train, (meta.win.to_numpy()[train] + rotation) % 3]
            blocks = (anchor[iphone, None] + rotation + np.arange(3)) % 3
            test_audio = audio[test[iphone, None], blocks]
            repeated_rows = np.repeat(test[iphone], 3)
            # Each row has identical acceleration, audio and latitude under both unit choices.
            test_x = np.column_stack([acceleration[UNITS[0]][repeated_rows],
                                      test_audio.reshape(-1, 52), latitude[repeated_rows]])
            np.testing.assert_array_equal(acceleration[UNITS[0]][repeated_rows], acceleration[UNITS[1]][repeated_rows])
            decisions = []
            for unit_index, unit in enumerate(UNITS):
                train_x = np.column_stack([acceleration[unit][train], train_audio, latitude[train]])
                features = np.vstack([train_x, test_x])
                train_idx = np.arange(len(train))
                test_idx = np.arange(len(train), len(features))
                predictions = fit_predict(features, np.r_[labels[train], labels[repeated_rows]],
                                          train_idx, test_idx, 1).reshape(-1, 3)
                for side, mask in enumerate((shared[iphone], ~shared[iphone])):
                    expected_idx = np.flatnonzero(iphone)[mask]
                    np.testing.assert_array_equal(predictions[mask],
                                                  expected[unit_index, rotation, side][:, expected_idx].T)
                decisions.append(predictions)
            audit.append({"plan": plan, "rotation": rotation, "train_windows": len(train),
                          "changed_android_train_windows": int(changed.sum()),
                          "iphone_test_windows": int(iphone.sum()), "changed_iphone_input_windows": 0,
                          "predictions_checked_against_archive": 2 * len(test_x),
                          "reference_predictions_changed_in_this_fit": int((decisions[0][:, 0] != decisions[1][:, 0]).sum())})
    pd.DataFrame(audit).to_csv(HERE / "iphone_raw_replay.csv", index=False)
    print(pd.DataFrame(audit).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    replay(parser.parse_args().cache)
