"""Independent checks of the confidence tiers, model provenance and paired counts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
OUT = HERE / "audit"
PRETRAINED = PILOT / "pretrained_teacher"
GROUPED = PILOT / "grouped_v2"
SEEDS = (20261121, 20261122, 20261123)
MAPS = (11231, 11232, 11233)
METHODS = ("ce", "kd", *(f"shuffle{k}" for k in MAPS), *(f"tier{k}" for k in MAPS))
IDENTITY = ["clip", "label", "group"]


def training_table(manifest, logits, fold):
    development = manifest[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)]
    members = development[development.fold.ne(fold)]
    other = development[development.fold.eq(fold)]
    assert set(members.group).isdisjoint(other.group)
    g = logits[logits.fold.eq(fold)].set_index("clip").loc[members["clip"]].copy()
    np.testing.assert_array_equal(g[["label", "group", "clip_fold"]], members[["label", "group", "fold"]])
    sign = (2 * g.label.to_numpy() - 1)[:, None]
    probabilities = expit(sign * g[["raw", "flip"]].to_numpy() / 2)
    assert (probabilities > .5).all()
    g[["raw_p", "flip_p"]] = probabilities
    g["q"] = probabilities.mean(axis=1)
    rank = g.groupby("label").q.rank(method="first")
    n = g.groupby("label").q.transform("size")
    g["high"] = rank > (n // 2)
    g["previous_high"] = g.q > g.groupby("label").q.transform("median")
    return g


def exploratory(tables):
    # Archived CPU CE and the earlier validation-selected GPU comparison are different protocols.
    trainers = pd.concat(tables, keys=range(4), names=["training_fold", "clip"]).reset_index()
    classes = ["clip", "label", "group", "clip_fold"]
    counts = trainers.groupby(classes, sort=False).size()
    assert len(counts) == 924 and counts.eq(3).all()
    clips = trainers.groupby(classes, sort=False).q.mean().reset_index().rename(columns={"clip_fold": "fold"})
    clips["high"] = clips.q > clips.groupby("label").q.transform("median")
    source = PILOT / "teacher_scale_control/analysis/results/predictions_fixed30.csv.gz"
    ce = pd.read_csv(source).query("condition == 'CE'")
    assert ce.epoch.eq(30).all() and set(ce.seed) == set(SEEDS)
    assert not ce.duplicated(["clip", "seed"]).any() and len(ce) == 924 * 3
    d = clips.merge(ce[IDENTITY + ["fold", "seed", "p"]], on=IDENTITY + ["fold"], validate="one_to_many")
    assert len(d) == len(ce)
    d["correct"] = d.p.gt(.5).eq(d.label)
    d.groupby(["label", "high"]).agg(clips=("clip", "nunique"), group_count=("group", "nunique"),
        decisions=("clip", "size"), correct=("correct", "sum"), accuracy=("correct", "mean")
    ).to_csv(OUT / "exploratory_ce_levels.csv")
    per_clip = d.groupby(IDENTITY + ["q"], sort=False, as_index=False).correct.mean()
    group_rows = []
    for (label, group), g in per_clip.groupby(["label", "group"]):
        n = len(g) // 2
        order = g.sort_values("q", kind="stable")
        bottom, top = order.iloc[:n], order.iloc[-n:]
        group_rows.append(dict(label=label, group=group, clips=len(g), each_half=n,
                               low_accuracy=bottom.correct.mean(), high_accuracy=top.correct.mean(),
                               difference=top.correct.mean() - bottom.correct.mean()))
    pd.DataFrame(group_rows).to_csv(OUT / "exploratory_ce_within_groups.csv", index=False)

    selected = pd.read_csv(PRETRAINED / "predictions.csv.gz")
    d = selected[selected.target.eq("val") & selected.method.isin(["kd", *(f"shuffle{k}" for k in MAPS)])].copy()
    d["ce_correct"] = d.ce_p.gt(.5).eq(d.label)
    d["teacher_correct"] = d.teacher_p.gt(.5).eq(d.label)
    d["correct"] = d.p.gt(.5).eq(d.label)
    assert len(d) == 924 * len(SEEDS) * 4 and not d.duplicated(["method", "seed", "clip"]).any()
    d.groupby(["method", "ce_correct", "teacher_correct"]).agg(
        opportunities=("clip", "size"), correct=("correct", "sum")
    ).to_csv(OUT / "exploratory_selected_opportunities.csv")


def mappings(tables):
    results = []
    for fold, g in enumerate(tables):
        old = pd.read_csv(GROUPED / "rlvs_full" / str(fold) / "donors.csv").set_index("clip")
        new = pd.read_csv(HERE / "mappings" / f"fold{fold}.csv").set_index("clip")
        pd.testing.assert_index_equal(old.index, g.index)
        pd.testing.assert_index_equal(new.index, g.index)
        np.testing.assert_array_equal(new.tier, g.high.astype(int))
        np.testing.assert_allclose(new.true_p_T2, g.q, rtol=0, atol=3e-15)
        np.testing.assert_allclose(new[["raw", "flip"]], g[["raw", "flip"]], rtol=2e-15, atol=2e-15)
        np.testing.assert_array_equal(new[["label", "group", "clip_fold"]], g[["label", "group", "clip_fold"]])
        for family, mapping in (("shuffle", old), ("tier", new)):
            for key in MAPS:
                assigned = g.loc[mapping[str(key)]].set_axis(g.index)
                assert set(mapping[str(key)]) == set(g.index) and mapping[str(key)].ne(g.index).all()
                assert mapping[str(key)].is_unique and g.label.equals(assigned.label)
                if family == "tier":
                    np.testing.assert_array_equal(g.high, assigned.high)
                difference = np.abs(g[["raw_p", "flip_p"]] - assigned[["raw_p", "flip_p"]]).mean(axis=1)
                for label, recipients in g.groupby("label"):
                    donors = assigned.loc[recipients.index]
                    results.append(dict(fold=fold, family=family, mapping=key, label=label,
                        assignments=len(recipients), paired_views=2 * len(recipients),
                        crossing_tier=recipients.high.ne(donors.high).sum(),
                        crossing_previous_median=recipients.previous_high.ne(donors.previous_high).sum(),
                        crossing_group=recipients.group.ne(donors.group).sum(),
                        mean_abs_target_shift=difference.loc[recipients.index].mean()))
    out = pd.DataFrame(results)
    assert len(out) == 48 and out.groupby("family").assignments.sum().eq(8316).all()
    out.to_csv(OUT / "mapping_checks.csv", index=False)


def compare_states(ours, theirs):
    a = torch.load(ours, map_location="cpu", weights_only=True)
    b = torch.load(theirs, map_location="cpu", weights_only=True)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), (ours, theirs)
    return len(a)


def models(tables):
    train_counts = [len(g) for g in tables]
    anchor = HERE / "anchor/kd_20261121"
    reference = PRETRAINED / "fits/0/kd_20261121"
    n_tensors = compare_states(anchor / "epoch_30.pt", reference / "epoch_30.pt")
    pd.testing.assert_frame_equal(pd.read_csv(anchor / "curves.csv"),
                                  pd.read_csv(reference / "curves.csv").iloc[:30], check_exact=True)
    environment = json.loads((reference / "done.json").read_text(encoding="utf-8"))
    assert torch.__version__ == environment["pytorch"] and torch.version.cuda == environment["cuda"]
    checks = []
    for fold in range(4):
        for seed in SEEDS:
            for method in METHODS:
                base = PRETRAINED
                if method.startswith("tier"):
                    base = HERE
                elif method == "ce":
                    base = PILOT / "epoch_threshold_review"
                path = base / "fits" / str(fold) / f"{method}_{seed}"
                info = json.loads((path / "done.json").read_text(encoding="utf-8"))
                for key in ("width", "parameters", "batch", "learning_rate", "head_dropout",
                            "bf16", "gpu", "cuda", "pytorch"):
                    assert info[key] == environment[key], (path, key)
                assert info["seed"] == seed and info["parameters"] == 19258
                assert info["train_clips"] == train_counts[fold] and info["val_clips"] == 924 - train_counts[fold]
                assert (path / "epoch_30.pt").is_file() and info["epochs"] >= 30
                assert info["method"] == ("ce" if method == "ce" else "kd")
                if base == HERE:
                    assert info["epochs"] == 30 and pd.read_csv(path / "curves.csv").epoch.tolist() == list(range(1, 31))
                    compare_states(path / "epoch_30.pt", path / "last.pt")
                checks.append(dict(fold=fold, seed=seed, method=method, checkpoint_epoch=30,
                    clips_fit=info["train_clips"], curves_endpoint=info["epochs"],
                    checkpoint=(path / "epoch_30.pt").relative_to(PILOT).as_posix()))
    pd.DataFrame(checks).to_csv(OUT / "checkpoint_checks.csv", index=False)
    return dict(anchor_equal_state_tensors=n_tensors, anchor_equal_curve_rows=30, students_scored=len(checks),
                newly_trained_tier_students=sum(r["method"].startswith("tier") for r in checks),
                batch=environment["batch"], pytorch=environment["pytorch"], cuda=environment["cuda"],
                gpu=environment["gpu"], bf16=environment["bf16"])


def prediction_identity(data, manifest, logits, tables):
    assert set(data.method) == set(METHODS) and set(data.seed) == set(SEEDS)
    assert not data.duplicated(["source", "fold", "seed", "method", "clip"]).any()
    np.testing.assert_allclose(data.p, expit(data.margin), rtol=0, atol=3e-15)
    expected = {
        "rlvs_dev": manifest.query("dataset == 'rlvs_full' and fold >= 0"),
        "rlvs_internal": manifest.query("dataset == 'rlvs_full' and fold == -1"),
        "owf": manifest.query("dataset == 'owf' and split in ['train','val','test']"),
        "hockey": manifest.query("dataset == 'hockey' and split == 'test'"),
    }
    assert set(data.source) == set(expected) and set(data.fold) == set(range(4))
    external = pd.read_csv(PILOT / "temperature_review/external_predictions.csv.gz")
    external = external[["source", "fold", "clip", "teacher"]].drop_duplicates()
    assert not external.duplicated(["source", "fold", "clip"]).any()
    summary = []
    for (source, fold), d in data.groupby(["source", "fold"]):
        train = tables[fold]
        members = expected[source]
        if source == "rlvs_dev":
            members = members[members.fold.eq(fold)]
        assert set(train.group).isdisjoint(members.group)
        qty = d.groupby(["seed", "method"]).size()
        assert len(qty) == len(SEEDS) * len(METHODS) and qty.eq(len(members)).all()
        support = d[IDENTITY + ["teacher_p", "eval_tier"]].drop_duplicates().set_index("clip")
        truth = members.set_index("clip")
        assert support.index.is_unique and set(support.index) == set(truth.index)
        np.testing.assert_array_equal(support[["label", "group"]], truth.loc[support.index, ["label", "group"]])
        if source.startswith("rlvs"):
            t = logits[logits.fold.eq(fold)].set_index("clip").loc[support.index]
            np.testing.assert_allclose(support.teacher_p, expit(t.raw), rtol=0, atol=1e-14)
            view_q = expit((2 * t.label.to_numpy() - 1)[:, None] * t[["raw", "flip"]].to_numpy() / 2)
            limits = train.groupby(["label", "high"]).q.agg(["min", "max"])
            cut = (limits.xs(False, level="high")["max"] + limits.xs(True, level="high")["min"]) / 2
            tier = np.where(view_q.mean(axis=1) >= t.label.map(cut), "high", "low")
            np.testing.assert_array_equal(support.eval_tier, tier)
        else:
            t = external[external.source.eq(source) & external.fold.eq(fold)].set_index("clip")
            np.testing.assert_allclose(support.teacher_p, t.loc[support.index, "teacher"], rtol=0, atol=1e-14)
            assert support.eval_tier.isna().all()
        summary.append(dict(source=source, fold=fold, clips=len(truth), groups=truth.group.nunique(),
                            nonviolent=truth.label.eq(0).sum(), violent=truth.label.eq(1).sum(), rows=len(d)))
    pd.DataFrame(summary).to_csv(OUT / "evaluation_identity.csv", index=False)
    weights = pd.read_csv(HERE / "scored_weights.csv")
    inputs = pd.read_csv(OUT / "checkpoint_checks.csv")
    keys = ["method", "fold", "seed"]
    check = weights.merge(inputs, on=keys, validate="one_to_one", suffixes=("_scored", "_expected"))
    assert len(check) == len(weights) == len(inputs) and check.epoch.eq(30).all()
    np.testing.assert_array_equal(check.checkpoint_scored, check.checkpoint_expected)


def archived_endpoints(data):
    dev = data[data.source.eq("rlvs_dev")]
    f1_errors = []
    for (fold, seed, method), g in dev[~dev.method.str.startswith("tier")].groupby(["fold", "seed", "method"]):
        base = PILOT / "epoch_threshold_review" if method == "ce" else PRETRAINED
        curve = pd.read_csv(base / "fits" / str(fold) / f"{method}_{seed}" / "development.csv")
        historical = curve.set_index("epoch").at[30, "val_f1"]
        f1_errors.append(abs(f1_score(g.label, g.p.gt(.5), average="macro") - historical))
    assert len(f1_errors) == 60 and max(f1_errors) < 1e-12
    historic = pd.read_csv(PILOT / "temperature_review/development_predictions.csv.gz")
    historic = historic.query("T == 2 and rule == 'fixed30'")
    assert len(historic) == 924 * 3 and historic.epoch.eq(30).all()
    keys = ["clip", "fold", "seed", "group", "label"]
    original = dev[dev.method.isin(["kd", "ce"])].pivot(index=keys, columns="method", values="p")
    old = historic.set_index(keys).loc[original.index]
    errors = np.abs(original[["kd", "ce"]].to_numpy() - old[["p", "ce"]].to_numpy())
    assert errors.max() < 1e-12
    return dict(archived_fixed30_f1_checks=len(f1_errors), largest_f1_abs=max(f1_errors),
                archived_fixed30_individual_probability_checks=errors.size, largest_probability_abs=errors.max())


def resampled_checks(data, published, posthoc):
    # Use clip-level confusion indicators, weighted by each clip's group multiplicity.
    checks, class_checks = [], []
    for source, d in data.groupby("source"):
        support = d[["fold", "clip", "group"]].drop_duplicates()
        groups = sorted(support.group.unique())
        repetitions = pd.DataFrame(0, index=range(2000), columns=groups)
        rng = np.random.default_rng(1121210)
        strata = [g for _, g in support.groupby("fold")] if source == "rlvs_dev" else [support]
        for s in strata:
            members = sorted(s.group.unique())
            repetitions[members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), len(repetitions))
        draws = {family: [] for family in ("kd", "shuffle", "tier")}
        recall_gaps = {family: [] for family in draws}
        for (fold, seed), part in d.groupby(["fold", "seed"]):
            p = part.pivot(index=["group", "label", "clip"], columns="method", values="p")
            groups_of_clips = p.index.get_level_values("group")
            weights = repetitions[groups_of_clips].to_numpy()
            y = p.index.get_level_values("label").to_numpy().astype(bool)
            support1, support0 = weights @ y, weights @ ~y
            for method in p:
                if method == "ce":
                    continue
                predicted = p[method].to_numpy() > .5
                tp, tn = weights @ (y & predicted), weights @ (~y & ~predicted)
                misses = support1 + support0 - tp - tn
                with np.errstate(divide="ignore", invalid="ignore"):
                    score = 100 * (tp / (2 * tp + misses) + tn / (2 * tn + misses))
                    separate = 100 * (tn / support0 - tp / support1)
                score[(support0 == 0) | (support1 == 0)] = np.nan
                family = method.rstrip("0123456789")
                draws[family].append(score)
                point = 100 * ((~predicted[~y]).mean() - predicted[y].mean())
                recall_gaps[family].append(np.r_[point, separate])
        estimates = {name: np.mean(parts, axis=0) for name, parts in draws.items()}
        for row in published[(published.source == source) & (published.metric == "f1_pp")].itertuples():
            delta = estimates[row.current] - estimates[row.reference]
            valid = delta[np.isfinite(delta)]
            limits = np.quantile(valid, [.025, .975])
            np.testing.assert_allclose(limits, [row.lo, row.hi], rtol=0, atol=1e-10)
            assert len(valid) == row.n_valid
            checks.append(dict(source=source, current=row.current, reference=row.reference,
                               recomputed_lo=limits[0], recomputed_hi=limits[1], valid_draws=len(valid)))
        imbalance = {name: np.mean(parts, axis=0) for name, parts in recall_gaps.items()}
        differences = {f"{a}-{b}": imbalance[a] - imbalance[b]
                       for a, b in (("tier", "shuffle"), ("kd", "tier"), ("kd", "shuffle"))}
        differences["(tier-shuffle)-(kd-tier)"] = differences["tier-shuffle"] - differences["kd-tier"]
        for row in posthoc[posthoc.source.eq(source)].itertuples():
            point, *samples = differences[row.comparison]
            valid = np.array(samples)[np.isfinite(samples)]
            low, high = np.quantile(valid, [.025, .975])
            assert len(valid) == row.n_valid and row.analysis_type == "posthoc"
            np.testing.assert_allclose([point, low, high], [row.delta_pp, row.lo_pp, row.hi_pp], rtol=0, atol=1e-10)
            class_checks.append(dict(source=source, comparison=row.comparison, delta_pp=point,
                                     lo_pp=low, hi_pp=high, valid_draws=len(valid)))
    pd.DataFrame(checks).to_csv(OUT / "f1_interval_checks.csv", index=False)
    pd.DataFrame(class_checks).to_csv(OUT / "posthoc_class_checks.csv", index=False)
    return dict(f1_intervals_checked=len(checks), posthoc_class_intervals_checked=len(class_checks))


def independent_stats(data):
    analysis = HERE / "analysis"
    rows = []
    for (source, fold, seed, method), g in data.groupby(["source", "fold", "seed", "method"]):
        pred = g.p.gt(.5)
        losses = np.logaddexp(0, (1 - 2 * g.label) * g.margin)
        rho = g.groupby("label")[["p", "teacher_p"]].apply(lambda t: t.p.corr(t.teacher_p, method="spearman")).mean()
        rows.append(dict(source=source, fold=fold, seed=seed, method=method,
            f1_pp=100 * f1_score(g.label, pred, average="macro"), auc=roc_auc_score(g.label, g.p),
            accuracy=pred.eq(g.label).mean(), nll=losses.mean(), teacher_rho=rho,
            recall0=(~pred[g.label == 0]).mean(), recall1=pred[g.label == 1].mean()))
    frame = pd.DataFrame(rows)
    keys = ["source", "fold", "seed", "method"]
    frame = frame.set_index(keys).sort_index()
    reference = pd.read_csv(analysis / "model_scores.csv").set_index(keys).sort_index()
    assert frame.index.equals(reference.index) and len(frame) == 4 * 96
    errors = (frame - reference[frame.columns]).abs().max()
    assert errors.max() < 1e-10
    frame = frame.reset_index()
    frame["family"] = frame.method.str.replace(r"\d+$", "", regex=True)
    means = frame.groupby(["source", "family"])[errors.index].mean()
    intervals = pd.read_csv(analysis / "intervals.csv")
    for row in intervals.itertuples():
        diff = means.at[(row.source, row.current), row.metric] - means.at[(row.source, row.reference), row.metric]
        np.testing.assert_allclose(row.delta, diff, rtol=0, atol=1e-10)
    events = pd.read_csv(analysis / "paired_transitions.csv")
    opportunity = pd.read_csv(analysis / "opportunities.csv")
    # Reconstruct events as Boolean masks on probabilities before averaging over mappings.
    for source, g in data.groupby("source"):
        keys = ["clip", "label", "group", "fold", "seed"]
        p = g.pivot(index=keys, columns="method", values="p")
        label = p.index.get_level_values("label")
        hit = p.gt(.5).eq(label, axis="index")
        teacher = g[g.method.eq("ce")].set_index(keys).loc[p.index, "teacher_p"].gt(.5).eq(label)
        for row in opportunity[opportunity.source.eq(source)].itertuples():
            sample = (label == row.label) & hit.ce.eq(row.ce_correct)
            if row.teacher_correct != "all":
                sample &= teacher.eq(row.teacher_correct == "yes")
            subset = hit[sample]
            cols = [col for col in p if col.startswith(row.family)]
            n_correct = subset[cols].sum().mean()
            assert row.decisions == len(subset) and row.unique_clips == subset.index.get_level_values("clip").nunique()
            assert abs(row.student_correct - n_correct) < 1e-10
        for row in events[events.source.eq(source)].itertuples():
            subset = hit[label == row.label]
            counts = []
            for key in MAPS:
                a = subset[row.current if row.current == "kd" else f"{row.current}{key}"]
                b = subset[row.reference if row.reference == "kd" else f"{row.reference}{key}"]
                counts.append([(a & ~b).sum(), (b & ~a).sum()])
            corrected, introduced = np.mean(counts, axis=0)
            assert row.decisions == len(subset)
            np.testing.assert_allclose([row.corrected, row.introduced, row.net],
                                       [corrected, introduced, corrected - introduced], rtol=0, atol=1e-10)
    resampling = resampled_checks(data, intervals, pd.read_csv(analysis / "class_interaction.csv"))
    return dict(single_model_metrics=len(frame) * len(errors), max_abs_metric_error=float(errors.max()),
                opportunity_rows_checked=len(opportunity), transition_rows_checked=len(events),
                mean_contrasts_checked=len(intervals), **resampling, prediction_rows=len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("exploratory", "mappings", "models", "all"), default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    manifest = pd.read_csv(GROUPED / "manifest.csv")
    logits = pd.read_csv(PRETRAINED / "teacher_logits.csv.gz")
    assert manifest["clip"].is_unique and not logits.duplicated(["fold", "clip"]).any()
    tables = [training_table(manifest, logits, fold) for fold in range(4)]
    exploratory(tables)
    if stage == "exploratory":
        return
    mappings(tables)
    if stage == "mappings":
        return
    result = models(tables)
    (OUT / "model_provenance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if stage == "all":
        data = pd.read_csv(HERE / "predictions.csv.gz", float_precision="round_trip")
        prediction_identity(data, manifest, logits, tables)
        result.update(archived_endpoints(data))
        result.update(independent_stats(data))
        (OUT / "completion.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
