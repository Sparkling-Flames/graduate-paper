"""Refit binary teacher heads on frozen RLVS development features (CPU only)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
TEACHER = HERE.parent
CS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
GATES = (0.609, 0.8, 0.9, 0.95, 0.99, 0.999)


def fit_head(features, labels, c):
    # Each clip contributes its original and horizontally flipped feature vector.
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=5000, tol=1e-8)
    model.fit(features.reshape(-1, 512), np.repeat(labels, 2))
    assert model.n_iter_.max() < model.max_iter
    return model


def score(labels, margin, reference):
    probability = expit(margin)
    correct = (margin > 0) == labels
    baseline_correct = (reference > 0) == labels
    signed_margin = (2 * labels - 1) * margin
    within = [spearmanr(reference[labels == y], margin[labels == y]).statistic for y in (0, 1)]
    return dict(
        clips=len(labels),
        macro_f1_pct=100 * f1_score(labels, margin > 0, average="macro"),
        auc=roc_auc_score(labels, probability),
        nll=log_loss(labels, probability),
        median_true_p_T1=np.median(expit(signed_margin)),
        median_true_p_T2=np.median(expit(signed_margin / 2)),
        corrected_vs_archived=np.sum(correct & ~baseline_correct),
        introduced_vs_archived=np.sum(~correct & baseline_correct),
        rho_all_to_archived=spearmanr(reference, margin).statistic,
        rho_within_to_archived=np.mean(within),
    )


def run(output):
    manifest = pd.read_csv(TEACHER.parent / "grouped_v2" / "manifest.csv")
    dev = manifest.query("dataset == 'rlvs_full' and fold >= 0").reset_index(drop=True)
    assert len(dev) == 924 and dev["clip"].is_unique and dev["group"].nunique() == 80
    assert set(dev.fold) == {0, 1, 2, 3} and dev.groupby("group").fold.nunique().eq(1).all()
    with np.load(TEACHER / "features.npz") as cache:
        positions = pd.Index(cache["clips"]).get_indexer(dev["clip"])
        assert (positions >= 0).all()
        x = cache["x"][positions]
    assert x.shape == (len(dev), 2, 512)
    labels = dev.label.to_numpy(dtype=int)
    archived = pd.read_csv(TEACHER / "teacher_logits.csv.gz").query("clip_fold >= 0")
    assignments = pd.read_csv(HERE / "inner_groups.csv")
    sweep, gates, crossfit, changes = [], [], [], []

    for fold in range(4):
        train = dev.fold.ne(fold).to_numpy()
        val = ~train
        with np.load(TEACHER / f"head_{fold}.npz") as head:
            reference = x @ head["coef"].ravel() + head["intercept"].item()
        recorded = archived[archived.fold.eq(fold)].set_index("clip").loc[dev["clip"]]
        np.testing.assert_allclose(reference, recorded[["raw", "flip"]], atol=1e-9, rtol=0)
        ref_raw = reference[:, 0]
        for c in CS:
            model = fit_head(x[train], labels[train], c)
            margin = model.decision_function(x[:, 0])
            for split, mask in (("train", train), ("val", val)):
                sweep.append(dict(fold=fold, C=c, split=split,
                                  **score(labels[mask], margin[mask], ref_raw[mask])))
            if c == 0.1:
                changed = val & ((margin > 0) != (ref_raw > 0))
                rows = dev.loc[changed, ["fold", "group", "clip", "label"]].copy()
                rows["p_violence_archived"] = expit(ref_raw[changed])
                rows["p_violence_C01"] = expit(margin[changed])
                rows["change"] = np.where((margin[changed] > 0) == labels[changed],
                                          "corrected", "introduced")
                changes.append(rows)

        confidence = expit(np.abs(reference[train])).ravel()
        for threshold in GATES:
            retained = np.count_nonzero(confidence >= threshold)
            gates.append(dict(fold=fold, threshold=threshold, views=len(confidence),
                              retained_views=retained, retained_fraction=retained / len(confidence)))

        x_train, y_train = x[train], labels[train]
        reference_train = ref_raw[train]
        crossfit.append(dict(fold=fold, target="archived_in_sample",
                             **score(y_train, reference_train, reference_train)))
        membership = assignments[assignments.outer_fold.eq(fold)].set_index("group")
        groups = dev.loc[train, "group"]
        assert membership.index.is_unique and set(membership.index) == set(groups)
        for version in ("inner_1_8_0", "inner_1_2_2"):
            inner = groups.map(membership[version]).to_numpy()
            assert set(inner) == {0, 1, 2}
            oof = np.empty(len(y_train))
            for inner_fold in range(3):
                held = inner == inner_fold
                head = fit_head(x_train[~held], y_train[~held], 1.0)
                oof[held] = head.decision_function(x_train[held, 0])
            crossfit.append(dict(fold=fold, target=version,
                                 **score(y_train, oof, reference_train)))

    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "teacher_C_sweep.csv": pd.DataFrame(sweep),
        "confidence_gate_retention.csv": pd.DataFrame(gates),
        "crossfit_target_diagnostic.csv": pd.DataFrame(crossfit),
        "C01_changed_clips.csv": pd.concat(changes),
    }
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE, help="Directory for the four result tables")
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
