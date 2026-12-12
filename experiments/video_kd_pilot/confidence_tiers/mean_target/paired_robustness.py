"""Paired sensitivity of the RLVS assignment contrasts on fixed development predictions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import METHODS, SEEDS, bootstrap_weights
from analyze_transfer import pair_credit


CONTRASTS = [("tier", "shuffle"), ("kd", "tier"), ("mean", "tier"), ("kd", "mean")]


def fold_stats(data, fold, groups, weights):
    p = data.pivot(index=["clip", "group", "label"], columns=["seed", "method"], values="p")
    assert p.notna().all().all() and set(p.columns.get_level_values("seed")) == set(SEEDS)
    labels = p.index.get_level_values("label").to_numpy()
    ids = p.index.get_level_values("group").to_numpy()
    pos = labels == 1
    sides = [np.unique(ids[m], return_inverse=True, return_counts=True) for m in (pos, ~pos)]
    (pg, pi, pn), (ng, ni, nn) = sides
    assert not set(pg) & set(ng)
    wi, wj = (weights[:, groups.get_indexer(g)] for g in (pg, ng))
    pairs = pi[:, None] * len(ng) + ni
    counts = pn[:, None] * nn

    def cell_means(matrix):
        return np.bincount(pairs.ravel(), weights=matrix.ravel()).reshape(counts.shape) / counts

    def average(matrix, equal_groups=False):
        # Pair sampling draws one group from each class, then one clip per group.
        left, right = (wi, wj) if equal_groups else (wi * pn, wj * nn)
        return ((left @ matrix) * right).sum(axis=1) / (left.sum(axis=1) * right.sum(axis=1))

    credits, f1, split = {}, {}, {}
    stable_diff = np.zeros(pairs.shape)
    stable_share = np.zeros(pairs.shape)
    for seed in SEEDS:
        for method in p[seed]:
            scores = p[seed, method].to_numpy()
            family = METHODS.get(method, method)
            win = pair_credit(scores[pos], scores[~pos])
            np.testing.assert_allclose(win.mean(), roc_auc_score(labels, scores), atol=1e-12)
            per_group_pair = cell_means(win)
            sample_weight = np.empty(len(labels))
            sample_weight[pos], sample_weight[~pos] = 1 / pn[pi], 1 / nn[ni]
            np.testing.assert_allclose(per_group_pair.mean(), roc_auc_score(labels, scores, sample_weight=sample_weight), atol=1e-12)
            credits.setdefault(family, []).append(per_group_pair)
            if method in ("mean", "kd"):
                split[seed, method] = win
                tp = wi @ np.bincount(pi, weights=scores[pos] > .5, minlength=len(pg))
                fp = wj @ np.bincount(ni, weights=scores[~pos] > .5, minlength=len(ng))
                fn, tn = wi @ pn - tp, wj @ nn - fp
                f1.setdefault(method, []).append(100 * (tp / (2*tp+fp+fn) + tn / (2*tn+fp+fn)))
        stable = ((p[seed, "kd"] > .5) == (p[seed, "mean"] > .5)).to_numpy()
        both = stable[pos, None] & stable[~pos]
        stable_diff += both * (split[seed, "kd"] - split[seed, "mean"]) / len(SEEDS)
        stable_share += both / len(SEEDS)
    cells = {fam: np.mean(mats, axis=0) for fam, mats in credits.items()}
    draws = {}
    for a, b in CONTRASTS:
        m = cells[a] - cells[b]
        draws[a, b, "clip"] = average(m)
        draws[a, b, "group"] = average(m, equal_groups=True)
    m = cells["kd"] - cells["mean"]
    diagnostic = {
        "both_decisions_unchanged": average(cell_means(stable_diff)),
        "at_least_one_changed": average(m - cell_means(stable_diff)),
        "unchanged_pair_fraction": average(cell_means(stable_share)),
        "f1_pp": np.mean(f1["kd"], axis=0) - np.mean(f1["mean"], axis=0),
    }
    # Magnitude and direction for each group against every opposite-class clip in its fold.
    influences = []
    for label, group_ids, sizes, values in [(1, pg, pn, m @ nn / nn.sum()), (0, ng, nn, pn @ m / pn.sum())]:
        for group, n, value in zip(group_ids, sizes, values):
            keep_delta = (draws["kd", "mean", "clip"][0] * sizes.sum() - n * value) / (sizes.sum()-n)
            influences.append(dict(fold=fold, label=label, group=group, clips=n, group_concordance_delta=value,
                                   fold_auc_without_group=keep_delta))
    return draws, diagnostic, influences


def summary(x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(delta=x[0], lo95=lo, hi95=hi)


def simultaneous_bands(draws):
    sd = draws[:, 1:].std(axis=1, ddof=1)
    max_z = np.abs((draws[:, 1:] - draws[:, :1]) / sd[:, None]).max(axis=0)
    width = np.quantile(max_z, .95) * sd
    return draws[:, 0] - width, draws[:, 0] + width


def source_comparison(archived, development, folder):
    # Only the exact and full-shuffle arms have scores at all four sources.
    draws = {"rlvs_dev": development}
    assert archived.groupby("group").source.nunique().eq(1).all()
    for seed, source in enumerate(["rlvs_internal", "owf", "hockey"], start=21701):
        rows = archived[archived.source.eq(source) & (archived.method.eq("kd") | archived.method.str.startswith("shuffle"))]
        groups, weights = bootstrap_weights(source, rows, 20000, seed=seed)
        values = []
        for _, part in rows.groupby("fold"):
            probs = part.pivot(index=["clip", "group", "label"], columns=["method", "seed"], values="p")
            assert probs.shape[1] == 12 and probs.notna().all().all()
            positive = probs.index.get_level_values("label") == 1
            group_ids = groups.get_indexer(probs.index.get_level_values("group"))
            first, second = group_ids[positive], group_ids[~positive]
            cells = first[:, None] * len(groups) + second
            delta = np.zeros(cells.shape)
            for (method, _), scores in probs.items():
                credit = pair_credit(scores[positive].to_numpy(), scores[~positive].to_numpy())
                delta += credit / 3 if method == "kd" else -credit / 9
            totals = np.bincount(cells.ravel(), weights=delta.ravel(), minlength=len(groups)**2).reshape(len(groups), -1)
            denominator = (weights @ np.bincount(first, minlength=len(groups))) * (
                weights @ np.bincount(second, minlength=len(groups)))
            values.append(((weights @ totals) * weights).sum(axis=1) / denominator)
        draws[source] = np.mean(values, axis=0)
    historical = pd.read_csv(HERE.parent / "analysis/intervals.csv").query(
        "current=='kd' and reference=='shuffle' and metric=='auc'").set_index("source")
    others = [s for s in draws if s != "rlvs_dev"]
    common_n = min(map(len, draws.values()))
    joint = np.stack([development[:common_n] - draws[s][:common_n] for s in others])
    low, high = simultaneous_bands(joint)
    result = []
    for source, x in draws.items():
        np.testing.assert_allclose(x[0], historical.loc[source, "delta"], atol=1e-12)
        row = dict(source=source, **summary(x), valid_draws=len(x)-1)
        if source != "rlvs_dev":
            # Resampling uses distinct RNG streams per source; all repeated predictions on a clip move together.
            n = min(len(development), len(x))
            row.update({"dev_minus_source_" + k: v for k, v in summary(development[:n]-x[:n]).items()})
            idx = others.index(source)
            row.update(simultaneous_low=low[idx], simultaneous_high=high[idx])
        result.append(row)
    pd.DataFrame(result).to_csv(folder / "source_comparison.csv", index=False)


def main():
    all_sources = pd.read_csv(HERE.parent / "predictions.csv.gz")
    archive = all_sources.query("source == 'rlvs_dev' and method != 'ce'")
    data = pd.concat([archive, pd.read_csv(HERE / "predictions.csv.gz")], ignore_index=True)
    groups, weights = bootstrap_weights("rlvs_dev", data, 20000)
    folds, diag, groups_report = [], [], []
    for fold, part in data.groupby("fold", sort=True):
        effects, explanation, influence = fold_stats(part, fold, groups, weights)
        folds.append(effects)
        diag.append(explanation)
        groups_report.extend(influence)
    pooled = {key: np.mean([f[key] for f in folds], axis=0) for key in folds[0]}
    comparisons = []
    for unit in ("clip", "group"):
        draws = np.stack([pooled[a, b, unit] for a, b in CONTRASTS])
        low, high = simultaneous_bands(draws)
        for i, (a, b) in enumerate(CONTRASTS):
            x = draws[i]
            comparisons.append(dict(current=a, reference=b, weighting=unit, **summary(x),
                                    simultaneous_low=low[i], simultaneous_high=high[i],
                                    valid_draws=len(x)-1))
    key = ("kd", "mean", "clip")
    out = []
    for i, dropped in enumerate(folds):
        rest = np.mean([f[key] for j, f in enumerate(folds) if j != i], axis=0)
        out.append(dict(omitted=i, fold_delta=dropped[key][0], **summary(rest)))
    influence = pd.DataFrame(groups_report)
    assert len(influence) == influence.group.nunique() == 80
    influence["overall_without_group"] = pooled[key][0] + (
        influence.fold_auc_without_group - influence.fold.map({i:f[key][0] for i,f in enumerate(folds)})) / 4
    findings = {k: np.mean([d[k] for d in diag], axis=0) for k in diag[0]}
    np.testing.assert_allclose(findings["both_decisions_unchanged"]+findings["at_least_one_changed"], pooled[key], atol=1e-12)
    reference = pd.read_csv(HERE / "intervals.csv").query("current=='kd' and reference=='mean'").set_index("metric")
    np.testing.assert_allclose([pooled[key][0], findings["f1_pp"][0]], reference.loc[["auc","f1_pp"],"delta"], atol=1e-12)
    folder = HERE / "statistics"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(comparisons).to_csv(folder / "assignment_contrasts.csv", index=False)
    pd.DataFrame(out).to_csv(folder / "leave_fold_out.csv", index=False)
    influence.to_csv(folder / "group_influence.csv", index=False)
    pd.DataFrame([dict(metric=k, **summary(x), lo90=np.quantile(x[1:], .05), hi90=np.quantile(x[1:], .95))
                  for k,x in findings.items()]).to_csv(folder / "decision_decomposition.csv", index=False)
    source_comparison(all_sources, pooled["kd", "tier", "clip"] + pooled["tier", "shuffle", "clip"], folder)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
