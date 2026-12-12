"""Reweight saved predictions, deleting one participant at a time within platform."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq


def components(truth, predictions):
    """Return each class's 2TP and its F1 denominator at each experimental cell."""
    labels = 15
    rows = []
    for values in predictions.reshape(-1, len(truth)):
        counts = np.bincount(labels * truth + values, minlength=labels**2).reshape(labels, labels)
        rows.append([2 * counts.diagonal(), counts.sum(0) + counts.sum(1)])
    return np.asarray(rows).reshape(*predictions.shape[:-1], 2, labels)


def report(directory):
    bundle = np.load(directory / "extra128.npz")
    truth = bundle["truth"].astype(int)
    pred = bundle["predictions"][:, :, :, 0]
    index = pd.read_csv(directory / "test_index.csv")
    np.testing.assert_array_equal(index.class_id, truth)
    np.testing.assert_array_equal(index.person, bundle["person"])
    people = {}
    for (platform, person), group in index.groupby(["platform", "person"]):
        ix = group.index.to_numpy()
        people[platform, person] = (len(ix), components(truth[ix], pred[..., ix]))
    totals = {}
    for platform in ["android", "iphone"]:
        matches = [v for (p, _), v in people.items() if p == platform]
        totals[platform] = sum(n for n, _ in matches), sum(cm for _, cm in matches)

    def crossing(exclude):
        rates = []
        for platform in ["android", "iphone"]:
            n, cm = totals[platform]
            if exclude is not None and platform == exclude[0]:
                size, remove = people[exclude]
                n, cm = n - size, cm - remove
            rates.append(cm / n)

        def gains(alpha):
            mixed = (1 - alpha) * rates[0] + alpha * rates[1]
            top, bottom = mixed[..., 0, :], mixed[..., 1, :]
            scores = 100 * np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0).mean(
                axis=-1
            )
            delta = (scores[1] - scores[0]).mean(axis=(0, 1))
            return delta[0], delta[1:].mean()

        grid = np.linspace(0, 1, 101)
        scan = np.array([gains(float(x)) for x in grid])
        transitions = np.flatnonzero(scan[:-1, 1] * scan[1:, 1] < 0)
        roots = [float(brentq(lambda x: gains(x)[1], grid[i], grid[i + 1])) for i in transitions]
        roots += grid[scan[:, 1] == 0].tolist()
        return {
            "unseen_roots": sorted(roots),
            "max_seen_gain_on_grid_pp": float(scan[:, 0].max()),
            "unseen_gain_at_observed_weight_pp": float(
                gains(len(index[index.platform == "iphone"]) / len(index))[1]
            ),
        }

    by_person = [
        {"omitted_platform": p, "omitted_person": int(i), **crossing((p, i))} for p, i in people
    ]
    return {
        "scope": "Post hoc; fixed models and within-platform composition of retained windows. Not a confidence interval.",
        "grid_step": 0.01,
        "all": crossing(None),
        "leave_one_out": by_person,
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    details = report(here.parents[2] / "studies/imu_next/fixed_audio_learners_20261203")
    print(json.dumps(details, indent=2))
