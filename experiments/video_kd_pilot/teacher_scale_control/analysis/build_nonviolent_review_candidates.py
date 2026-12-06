"""Describe all frozen nonviolent development predictions for manual review.

This script trains no models, changes no labels, and excludes no clips. The
output is a subsequent label/scene review list, not an input to this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


CONDITIONS = ["CE", "C1", "scaled_C1", "C01"]
SEEDS = [20261121, 20261122, 20261123]
IDENTITY = ["clip", "index", "label", "group", "fold"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source, output = args.predictions.resolve(), args.output.resolve()
    assert source != output
    source_hash = sha256(source)
    frozen = pd.read_csv(source)
    assert frozen.epoch.eq(30).all()
    assert set(CONDITIONS).issubset(frozen.condition.unique())
    trained = frozen[frozen.condition.isin(CONDITIONS)].copy()
    assert set(trained.seed) == set(SEEDS)
    assert not trained.duplicated(["condition", "seed", "clip"]).any()
    assert trained.groupby(["condition", "seed"]).size().eq(924).all()
    identity = trained[IDENTITY].drop_duplicates()
    assert len(identity) == 924 and identity["clip"].is_unique
    assert identity.group.nunique() == 80
    assert identity.groupby("group").fold.nunique().eq(1).all()
    nv = trained[trained.label.eq(0)].copy()
    result = identity[identity.label.eq(0)].sort_values("index").set_index("clip")
    assert len(result) == 340 and result.group.nunique() == 25
    assert nv.groupby(["condition", "seed"]).size().eq(340).all()
    assert np.isfinite(nv[["p", "margin"]]).all().all()
    assert nv.p.between(0, 1).all()
    assert np.array_equal(nv.p.gt(.5), nv.margin.gt(0))

    counts = {}
    for condition in CONDITIONS:
        part = nv[nv.condition.eq(condition)]
        probabilities = part.pivot(index="clip", columns="seed", values="p").loc[result.index, SEEDS]
        margins = part.pivot(index="clip", columns="seed", values="margin").loc[result.index, SEEDS]
        assert not probabilities.isna().any().any() and not margins.isna().any().any()
        fp = margins.gt(0).sum(axis=1)
        high_fp = margins.ge(np.log(19.0)).sum(axis=1)
        result[f"{condition}_false_positive_seeds"] = fp
        result[f"{condition}_high_conf_false_positive_seeds"] = high_fp
        for seed in SEEDS:
            result[f"{condition}_p_violence_seed{seed}"] = probabilities[seed]
        result[f"{condition}_p_violence_mean"] = probabilities.mean(axis=1)
        result[f"{condition}_p_violence_max"] = probabilities.max(axis=1)
        counts[condition] = {
            "false_positive_seed_counts": {str(n): int(fp.eq(n).sum()) for n in range(4)},
            "high_conf_false_positive_seed_counts": {str(n): int(high_fp.eq(n).sum()) for n in range(4)},
            "persistent_false_positive_clips": int(fp.eq(3).sum()),
            "persistent_false_positive_material_groups": int(result.loc[fp.eq(3), "group"].nunique()),
            "false_positive_judgments_across_three_seeds": int(fp.sum()),
            "high_conf_false_positive_judgments_across_three_seeds": int(high_fp.sum()),
        }

    result["scaled_C1_persistent_false_positive"] = result.scaled_C1_false_positive_seeds.eq(3)
    columns = [f"{condition}_false_positive_seeds" for condition in CONDITIONS]
    result["all_training_conditions_persistent_false_positive"] = result[columns].eq(3).all(axis=1)
    assert len(result) == 340 and result.index.is_unique
    output.parent.mkdir(parents=True, exist_ok=True)
    result.reset_index().to_csv(output, index=False)
    scope = {
        "source_predictions": str(source),
        "source_sha256": source_hash,
        "output_sha256": sha256(output),
        "script_sha256": sha256(Path(__file__)),
        "epoch": 30,
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "unique_nonviolent_clips_retained": len(result),
        "nonviolent_material_groups": int(result.group.nunique()),
        "per_condition": counts,
        "scaled_C1_persistent_false_positive_clips": int(result.scaled_C1_persistent_false_positive.sum()),
        "all_training_conditions_persistent_false_positive_clips": int(result.all_training_conditions_persistent_false_positive.sum()),
        "all_training_conditions_persistent_false_positive_groups": int(result.loc[result.all_training_conditions_persistent_false_positive, "group"].nunique()),
        "probability_columns": "Recorded probability of violence (class 1), not probability of the predicted class.",
        "false_positive_rule": "Nonviolent ground truth and student margin > 0; margin == 0 predicts nonviolence.",
        "high_conf_false_positive_rule": "Nonviolent ground truth and margin >= log(19), equivalent to p(violence) >= .95 without probability-rounding ambiguity.",
        "sorting": "Original manifest index; all 340 nonviolent clips retained.",
        "use": "Descriptive subsequent human label/scene review list only; not used for this round of training, sample exclusion, relabeling, or effect estimation.",
        "independence": "Three seeds repeat each clip; four conditions repeat the same clips. Counts of model judgments are not counts of independent videos.",
    }
    assert sha256(source) == source_hash
    output.with_suffix(".scope.json").write_text(json.dumps(scope, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({
        "retained_nonviolent_clips": len(result),
        "persistent_false_positive_clips_by_condition": {c: counts[c]["persistent_false_positive_clips"] for c in CONDITIONS},
        "scaled_C1_persistent_false_positive": scope["scaled_C1_persistent_false_positive_clips"],
        "all_training_conditions_persistent_false_positive": scope["all_training_conditions_persistent_false_positive_clips"],
        "source_unchanged": True,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
