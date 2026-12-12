"""Rebuild the original two RBF arms to distinguish equality of inputs and labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
IMU = HERE.parents[1] / "imu_next"
sys.path.insert(0, str(IMU))
from fixed_train_audio_20261202.experiment import UNITS, inputs
from learner_context_20261202.run import standardized


def run(cache):
    meta, acceleration, audio, latitude, test, plans = inputs(cache)
    platform = meta.platform.to_numpy()
    labels, _ = pd.factorize(meta.label, sort=True)
    anchor = (3 - meta.iloc[test].groupby("record").win.transform("sum")).to_numpy()
    with np.load(IMU / "fixed_audio_learners_20261203/rbf_by_platform.npz") as archive:
        saved = archive["predictions"]
        np.testing.assert_array_equal(archive["truth"], labels[test])
    rebuilt = np.full_like(saved, -1)
    stats = []
    for rotation in range(3):
        for split, (train, seen) in enumerate(plans):
            tr = np.arange(len(train))
            rows = np.r_[train, np.tile(test, 3)]
            te = np.arange(len(train), len(rows))
            train_block = audio[train, (meta.win.to_numpy()[train] + rotation) % 3]
            blocks = [audio[test, (anchor + rotation + offset) % 3] for offset in range(3)]
            all_audio = np.vstack([train_block, *blocks])
            matrices, decisions, constant_columns = [], [], {}
            for unit_idx, unit in enumerate(UNITS):
                values = np.column_stack([acceleration[unit][rows], all_audio, latitude[rows]])
                scaled = standardized(values, tr, platform[rows], True)
                matrices.append(scaled)
                for group in ["android", "iphone"]:
                    group_train = tr[platform[rows][tr] == group]
                    scaler = StandardScaler().fit(values[group_train, :66])
                    constant_columns[f"{unit}_{group}"] = np.flatnonzero(scaler.var_ == 0).tolist()
                model = SVC(C=1, gamma="scale", kernel="rbf", class_weight="balanced")
                model.fit(scaled[tr], labels[rows][tr])
                pred = model.predict(scaled[te]).reshape(3, -1)
                decisions.append(model.decision_function(scaled[te]))
                for side, mask in enumerate((seen, ~seen)):
                    rebuilt[unit_idx, rotation, 0, side][:, mask] = pred[:, mask]
            diff = np.abs(matrices[0] - matrices[1])
            stats.append(
                {
                    "rotation": rotation,
                    "split": split,
                    "training_windows": len(train),
                    "test_windows": len(test),
                    "train_acc_max_abs": float(diff[tr, :66].max()),
                    "test_acc_max_abs": float(diff[te, :66].max()),
                    "other_53_features_max_abs": float(diff[:, 66:].max()),
                    "decision_function_max_abs": float(np.max(np.abs(decisions[0] - decisions[1]))),
                    "constant_acc_columns_zero_based": constant_columns,
                }
            )
    np.testing.assert_array_equal(rebuilt, saved)
    np.testing.assert_array_equal(rebuilt[0], rebuilt[1])
    return {
        "scope": "Existing data and fixed RBF design; six paired fits",
        "paired_output_labels": int(rebuilt[0].size),
        "reproduced_labels": int(rebuilt.size),
        "fits": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake_cache", type=Path)
    with threadpool_limits(limits=1):
        print(json.dumps(run(parser.parse_args().intake_cache), indent=2))
