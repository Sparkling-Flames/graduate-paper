"""Compare overlap at similar acoustic distance within the very same recording."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def run():
    source = pd.read_csv(HERE / "audio_pairs.csv")
    distance = source.pivot(index=["rotation", "record"], columns="condition", values="distance")
    with np.load(HERE / "predictions.npz") as data:
        models, conditions = data["models"].tolist(), data["conditions"].tolist()
        predictions, truth, person, record = (data[k] for k in ["predictions", "truth", "person", "record"])
    nseeds = predictions.shape[3]
    ref = distance.shift_85
    record_person = source.drop_duplicates("record").set_index("record").person
    roster = record_person.loc[distance.index.get_level_values("record")].to_numpy()
    summaries, details = [], []
    for shift in (32, 48, 64):
        name = f"shift_{shift}"
        partial = distance[name]
        caliper = np.maximum(partial, ref) <= 1.1 * np.minimum(partial, ref)
        same_people = pd.Series(np.isin(roster, np.unique(roster[caliper])), index=distance.index)
        for band, selected in (("all_for_matched_people", same_people), ("within_10pct", caliper),
                               ("overlap_no_closer", caliper & (partial >= ref))):
            keep = selected.unstack("record").loc[range(3), record].to_numpy()
            included = np.unique(person[keep.any(axis=0)])
            weights = np.random.default_rng(2718).multinomial(len(included), np.full(len(included), 1/len(included)), 2000)
            for m, model in enumerate(models):
                partial_hits = (predictions[m, :, :, :, conditions.index(name)] == truth).sum(axis=2)
                disjoint_hits = (predictions[m, :, :, :, conditions.index("shift_85")] == truth).sum(axis=2)
                correct_change = partial_hits - disjoint_hits
                per_person = []
                for who in included:
                    mask = keep & (person == who)
                    hits = correct_change[:, mask].sum(axis=1)
                    change = 100 * hits / (mask.sum() * nseeds)
                    per_person.append(change)
                    details.append((model, shift, band, who, mask.sum(), *change, change[0] - change[1]))
                rates = np.array(per_person)
                gap = rates[:, 0] - rates[:, 1]
                lo, hi = np.percentile(weights @ gap / len(included), [2.5, 97.5])
                summaries.append((model, shift, 84 - shift, band, selected.sum(), len(np.unique(record[keep.any(axis=0)])),
                    len(included), len(np.unique(truth[keep.any(axis=0)])), partial[selected].median(), ref[selected].median(),
                    *rates.mean(axis=0), gap.mean(), lo, hi, int((gap > 0).sum()), int((gap == 0).sum()), int((gap < 0).sum())))
    summary = pd.DataFrame(summaries, columns=["model", "shift", "shared_frames", "match", "record_rotations",
        "records", "people", "classes", "overlap_median_distance", "disjoint_median_distance", "native_change_pp",
        "common_g_change_pp", "gap_change_pp", "lo", "hi", "people_plus", "people_zero", "people_minus"])
    summary.to_csv(HERE / "matched_overlap.csv", index=False, float_format="%.8f")
    pd.DataFrame(details, columns=["model", "shift", "match", "person", "window_rotations", "native_change_pp",
        "common_g_change_pp", "gap_change_pp"]).to_csv(HERE / "matched_overlap_people.csv", index=False, float_format="%.8f")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
