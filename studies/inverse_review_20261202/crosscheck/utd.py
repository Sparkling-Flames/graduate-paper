"""Independently check whether a signed direction statistic survives a closed path."""
import argparse
from itertools import combinations
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent


def read_trials(cache):
    ids, phases, areas = [], [], []
    with ZipFile(cache / "Inertial.zip") as inertial, ZipFile(cache / "Skeleton.zip") as skeleton:
        bones = {Path(name).name: name for name in skeleton.namelist()}
        for name in sorted(inertial.namelist()):
            m = re.fullmatch(r"a(\d+)_s(\d+)_t(\d+)_inertial\.mat", Path(name).name)
            if not m:
                continue
            act, person, trial = map(int, m.groups())
            if act not in [1, 2, 9, 10, 24, 25]:
                continue
            raw = loadmat(inertial.open(name))["d_iner"]
            t = np.arange(len(raw))
            grid = np.linspace(0, len(t) - 1, 64)
            omega = np.column_stack([np.interp(grid, t, col) for col in raw[:, 3:6].T])
            phases.append(omega.reshape(16, 4, 3).mean(1))
            joints = loadmat(skeleton.open(bones[f"a{act}_s{person}_t{trial}_skeleton.mat"]))["d_skel"]
            hand = median_filter((joints[11] - joints[8]).T, size=(3, 1), mode="nearest")
            # Fan triangles about the first point give the signed area of the closed path.
            edges = hand - hand[0]
            areas.append(np.cross(edges[:-1], edges[1:]).sum(0) / 2)
            ids.append((act, person, trial))
    assert len(ids) == len(set(ids)) == 192
    return np.array(ids), np.stack(phases), np.stack(areas)


def evaluate(cache):
    ids, rates, areas = read_trials(cache)
    actions, people, repeats = ids.T
    rows = []
    for first in [1, 9, 24]:
        for source in [first, first + 1]:
            other = 2 * first + 1 - source
            two_classes = np.isin(actions, [source, other])
            for held in sorted(set(people)):
                train = (people != held) & (actions == source)
                test = np.flatnonzero((people == held) & two_classes)
                assert train.sum() == 28 and len(test) == 8
                selections = [("all_source", "-", train)]
                for donor_pair in combinations(np.unique(people[train]), 2):
                    sel = train & np.isin(people, donor_pair) & (repeats == 1)
                    assert sel.sum() == 2
                    selections.append(("two_source", "-".join(map(str, donor_pair)), sel))
                for budget, donors, selected in selections:
                    for representation in ["gyro", "area"]:
                        if representation == "gyro":
                            center = rates[selected].mean((0, 1))
                            scale = rates[selected].std((0, 1)).clip(min=np.finfo(float).eps)
                            features = rates[test].mean(1)
                        else:
                            center = areas[selected].mean(0)
                            scale = areas[selected].std(0).clip(min=1e-6)
                            features = areas[test]
                        # Nearest of +center and -center is the sign of a weighted inner product.
                        scores = features @ (center / scale ** 2)
                        for i, score in zip(test, scores):
                            rows.append((budget, donors, representation, held, source, actions[i],
                                         repeats[i], source if score >= 0 else other))
    df = pd.DataFrame(rows, columns=["budget", "donors", "representation", "held", "source", "action", "trial", "prediction"])
    df["correct"] = (df.action == df.prediction).astype(int)
    original_dir = HERE.parent / "utd"
    orig = pd.read_csv(original_dir / "simple_rule_predictions.csv")
    gyro = orig.query("features=='gyro_mean3' and method=='source_centroid'")
    bone = pd.read_csv(original_dir / "skeleton_area_predictions.csv")
    for rep, old in [("gyro", gyro), ("area", bone)]:
        keys = ["held", "source", "action", "trial"]
        check = df[(df.budget == "all_source") & (df.representation == rep)].merge(
            old[keys + ["prediction"]], on=keys, suffixes=("_rerun", "_published"), validate="one_to_one")
        assert len(check) == 384 and (check.prediction_rerun == check.prediction_published).all()
    df.to_csv(HERE / "utd_predictions.csv.gz", index=False)
    unit = df.groupby(["budget", "representation", "held", "source", "action", "trial"]).correct.mean()
    out = unit.groupby(["budget", "representation", "source", "action"]).agg(["mean", "size"])
    out.to_csv(HERE / "utd_directions.csv")
    for action in [9, 10]:
        area_z = areas[actions == action, 2]
        print("Signed Z area range:", action, area_z.min(), area_z.max())
    print(unit.groupby(["budget", "representation", "source"]).mean().unstack().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    evaluate(p.parse_args().cache)
