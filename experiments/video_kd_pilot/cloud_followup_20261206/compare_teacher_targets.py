"""Compare two teacher target caches on the fixed outer-training membership only.

The CSV schema is fold/clip/clip_fold/label/raw/flip; group is optional. Other
rows are rejected by fold/clip identity before their labels or margins are used.
This is a target diagnostic, not a student-gradient or validation experiment.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from scipy.stats import spearmanr


def require(condition, message):
    if not condition:
        raise ValueError(message)


def open_csv(path):
    return gzip.open(path, "rt", newline="") if path.suffix == ".gz" else path.open(newline="")


def membership(repo):
    path = repo / "experiments/video_kd_pilot/grouped_v2/manifest.csv"
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] != "rlvs_full" or int(row["fold"]) < 0:
                continue
            rows.append(dict(clip=row["clip"], clip_fold=int(row["fold"]),
                             label=int(row["label"]), group=row["group"]))
    dev = pd.DataFrame(rows)
    require(len(dev) == 924 and dev["clip"].is_unique, "Expected 924 unique development clips")
    require(set(dev.clip_fold) == {0, 1, 2, 3} and set(dev.label) == {0, 1}, "Unexpected folds or labels")
    require(dev.group.nunique() == 80 and dev.groupby("group").clip_fold.nunique().eq(1).all(),
            "Expected 80 groups isolated between folds")
    train = pd.concat([dev.loc[dev.clip_fold.ne(fold)].assign(fold=fold)
                       for fold in range(4)], ignore_index=True)
    require(train.groupby("fold").size().to_dict() == {0: 704, 1: 705, 2: 698, 3: 665},
            "Training membership differs from the fixed four-fold split")
    return train[["fold", "clip", "clip_fold", "label", "group"]]


def load_targets(path, train):
    allowed = {(r.fold, r.clip): r for r in train.itertuples(index=False)}
    retained, ignored = {}, 0
    with open_csv(path) as stream:
        reader = csv.DictReader(stream)
        require({"fold", "clip", "clip_fold", "label", "raw", "flip"}.issubset(reader.fieldnames or []),
                f"Missing teacher-logit columns: {path}")
        for row in reader:
            key = (int(row["fold"]), row["clip"])
            if key not in allowed:
                ignored += 1
                continue
            expected = allowed[key]
            require(key not in retained, f"Duplicate training target: {key}")
            require(int(row["clip_fold"]) == expected.clip_fold and int(row["label"]) == expected.label,
                    f"Target label/fold disagrees with manifest: {key}")
            if "group" in row:
                require(row["group"] == expected.group, f"Target group disagrees with manifest: {key}")
            margins = np.array([float(row["raw"]), float(row["flip"])], dtype=np.float64)
            require(np.isfinite(margins).all(), f"Non-finite training margins: {key}")
            retained[key] = margins
    require(set(retained) == set(allowed), f"Missing {len(set(allowed) - set(retained))} training targets: {path}")
    values = np.stack([retained[(r.fold, r.clip)] for r in train.itertuples(index=False)])
    return values, ignored


def correlation(x, y, rank=False):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic if rank else np.corrcoef(x, y)[0, 1])


def summarize(part, temperature, fold):
    teachers = []
    for side in ("left", "right"):
        m, q = part[f"{side}_margin"].to_numpy(), part[f"{side}_q"].to_numpy()
        y = part.label.to_numpy()
        # The two views are emitted consecutively in raw/flip order for each key.
        mv, qv = m.reshape(-1, 2), q.reshape(-1, 2)
        entropy = -xlogy(q, q) - xlogy(1 - q, 1 - q)
        teachers.append(dict(fold=fold, teacher=side, temperature=temperature,
            training_clip_instances=len(part)//2, distinct_clips=part["clip"].nunique(), views=len(part),
            train_accuracy=float(np.mean((m > 0) == y)),
            raw_train_accuracy=float(np.mean((mv[:, 0] > 0) == y[::2])),
            flip_train_accuracy=float(np.mean((mv[:, 1] > 0) == y[::2])),
            mean_abs_margin=float(np.abs(m).mean()),
            mean_entropy_nats_at_temperature=float(entropy.mean()),
            mean_maxprob_at_temperature=float(np.maximum(q, 1 - q).mean()),
            q_label_pearson=correlation(q, y),
            mean_q_given_label0=float(q[y == 0].mean()),
            mean_q_given_label1=float(q[y == 1].mean()),
            raw_flip_prediction_agreement=float(np.mean((mv[:, 0] > 0) == (mv[:, 1] > 0))),
            raw_flip_mean_abs_margin_difference=float(np.abs(mv[:, 0] - mv[:, 1]).mean()),
            raw_flip_mean_abs_q_difference=float(np.abs(qv[:, 0] - qv[:, 1]).mean()),
            raw_flip_q_pearson=correlation(qv[:, 0], qv[:, 1])))
    dm = part.right_margin.to_numpy() - part.left_margin.to_numpy()
    dq = part.right_q.to_numpy() - part.left_q.to_numpy()
    paired = dict(fold=fold, temperature=temperature, training_clip_instances=len(part)//2,
        distinct_clips=part["clip"].nunique(), views=len(part),
        mean_abs_margin_difference=float(np.abs(dm).mean()),
        mean_signed_margin_difference_right_minus_left=float(dm.mean()),
        mean_abs_target_probability_difference=float(np.abs(dq).mean()),
        prediction_agreement=float(np.mean((part.left_margin > 0) == (part.right_margin > 0))),
        paired_q_pearson=correlation(part.left_q, part.right_q),
        paired_q_spearman=correlation(part.left_q, part.right_q, rank=True))
    for label in (0, 1):
        subset = part.loc[part.label.eq(label)]
        paired[f"paired_q_pearson_label{label}"] = correlation(subset.left_q, subset.right_q)
        paired[f"paired_q_spearman_label{label}"] = correlation(subset.left_q, subset.right_q, rank=True)
        paired[f"mean_abs_target_probability_difference_label{label}"] = float(
            np.abs(subset.right_q - subset.left_q).mean())
    return teachers, paired


def main(repo, left_logits, right_logits, output, temperature=2.):
    require(np.isfinite(temperature) and temperature > 0, "Temperature must be finite and positive")
    repo, left_logits, right_logits, output = (Path(p).resolve() for p in
                                              (repo, left_logits, right_logits, output))
    train = membership(repo)
    left, left_ignored = load_targets(left_logits, train)
    right, right_ignored = load_targets(right_logits, train)
    paired = train.loc[train.index.repeat(2)].reset_index(drop=True)
    paired["view"] = np.tile(["raw", "flip"], len(train))
    for side, margins in [("left", left), ("right", right)]:
        paired[f"{side}_margin"] = margins.reshape(-1)
        with np.errstate(over="ignore"):
            paired[f"{side}_q"] = expit(margins.reshape(-1) / temperature)
    require(len(paired) == 5544 and paired.clip_fold.ne(paired.fold).all(),
            "Expected exactly 5,544 outer-training clip/view instances")
    paired["abs_margin_difference"] = np.abs(paired.right_margin - paired.left_margin)
    paired["abs_target_probability_difference"] = np.abs(paired.right_q - paired.left_q)
    teacher_rows, pair_rows = [], []
    for fold, part in [*paired.groupby("fold", sort=True), ("all", paired)]:
        teachers, pair = summarize(part, temperature, fold)
        teacher_rows.extend(teachers)
        pair_rows.append(pair)
    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / "training_membership.csv", index=False)
    paired.to_csv(output / "paired_training_targets.csv.gz", index=False)
    pd.DataFrame(teacher_rows).to_csv(output / "teacher_summary.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(output / "paired_summary.csv", index=False)
    scope = dict(temperature=temperature, left_logits=str(left_logits), right_logits=str(right_logits),
        membership="fixed manifest: dataset=rlvs_full, clip_fold>=0, clip_fold!=outer fold",
        training_clip_instances=2772, clip_view_instances=5544, distinct_development_clips=924,
        excluded_input_rows_left=left_ignored, excluded_input_rows_right=right_ignored,
        excluded_rows_target_values_used=False, validation_or_heldout_metrics_computed=False,
        selected_targets_sha256=hashlib.sha256(paired.to_csv(index=False).encode()).hexdigest(),
        training_membership_sha256=hashlib.sha256(train.to_csv(index=False).encode()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        target_definition="margin=z1-z0; logits=[-margin/2,+margin/2]; q=P(class1)=sigmoid(margin/T)",
        accuracy_definition="fraction correct over raw and flip training views; margin=0 predicts class0",
        entropy_units="nats", q_class_relation="Pearson(q,label); paired teacher q correlations also within each true class",
        aggregate="all pools training instances; clips repeat across three folds and two views; not independent samples",
        limitations="Training-target description only; no student gradients/training, no validation calibration, no causal attribution. "
                    "Fixed T and lambda do not ensure equal KD gradient scale for different teacher targets.")
    (output / "scope.json").write_text(json.dumps(scope, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(teacher_rows).to_string(index=False))
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--left-logits", type=Path, required=True)
    parser.add_argument("--right-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=2.)
    args = parser.parse_args()
    main(args.repo, args.left_logits, args.right_logits, args.output, args.temperature)
