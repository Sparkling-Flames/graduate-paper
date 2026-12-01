"""Reanalyse saved, exactly paired unit decisions and downstream outcomes.

No training, inference, new target-label-based deployable policy, or downloads.
Run from any directory with Python, numpy and pandas.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CYCLE = ROOT / "studies/prompt_cycle_20261130"
G = 9.80665
KEY = ["domain", "condition", "person", "batch"]
BASE_MODEL = "diet_resnetse5_uci"
MIXTURES = [0, .01, .10, .50, .90, 1]
N_SIM = 1000
SEED = 20261201
CLASSES = {0: "sitting", 1: "standing", 2: "walking", 3: "upstairs", 4: "downstairs", 5: "lying"}


def write(frame, name):
    frame.to_csv(HERE / name, index=False)


def load():
    first = CYCLE / "experiment/unit_choice"
    candidates = pd.read_csv(first / "candidate_scores.csv", dtype={"person": str})
    original = pd.read_csv(first / "decisions.csv", dtype={"person": str})
    gyro = pd.read_csv(CYCLE / "argument/gyro_reference/decisions.csv", dtype={"person": str})
    ratio = pd.read_csv(CYCLE / "argument/gyro_reference/ratio_decisions.csv", dtype={"person": str})
    assert not candidates.duplicated(KEY + ["candidate"]).any()
    assert (candidates.groupby(KEY).size() == 2).all()
    assert (candidates.groupby(KEY).n.nunique() == 1).all()
    assert set(candidates.candidate) == {1., G}

    frames = [original]
    physical = original.query("method == 'documented'")[KEY + ["physical", "n"]]
    for method, chosen in [
        ("gyro_64", gyro[KEY + ["gyro_choice"]].rename(columns={"gyro_choice": "choice"})),
        ("fixed_ratio", ratio.query("method == 'ratio' and device == 'none'")
         [KEY + ["chosen"]].rename(columns={"chosen": "choice"})),
    ]:
        rows = chosen.merge(physical, on=KEY, validate="one_to_one")
        rows = rows.merge(candidates[KEY + ["candidate", "hits"]],
                          left_on=KEY + ["choice"], right_on=KEY + ["candidate"],
                          validate="one_to_one").drop(columns="candidate")
        rows["method"] = method
        rows["unit_correct"] = rows.choice == rows.physical
        frames.append(rows)
    d = pd.concat(frames, ignore_index=True)
    check = d.merge(candidates[KEY + ["candidate", "hits", "n"]],
                    left_on=KEY + ["choice"], right_on=KEY + ["candidate"],
                    validate="many_to_one", suffixes=("", "_saved"))
    assert len(check) == len(d)
    assert (check.hits == check.hits_saved).all() and (check.n == check.n_saved).all()
    assert not d.duplicated(KEY + ["method"]).any()
    assert (d.groupby(KEY).method.nunique() == 8).all()
    truth_ref = d.query("method == 'documented'")[KEY + ["hits"]].rename(columns={"hits": "documented_hits"})
    d = d.merge(truth_ref, on=KEY, validate="many_to_one")
    d["errors"] = d.n - d.hits
    d["error_rate"] = d.errors / d.n
    d["unit_error"] = ~d.unit_correct
    d["normalization_gain_hits"] = d.documented_hits - d.hits
    d["normalization_gain_rate"] = d.normalization_gain_hits / d.n

    # Available calibration-only ambiguity scores. None is calibrated as a probability.
    margin_rows = []
    for score, method in [("bn_loss", "BN"), ("rms_loss", "source_RMS")]:
        t = candidates.pivot(index=KEY, columns="candidate", values=score)
        z = (t[1.] - t[G]).abs().rename("calibration_margin").reset_index()
        margin_rows.append(z.assign(method=method))
    z = gyro[KEY].copy()
    z["calibration_margin"] = (gyro.loss_1 - gyro.loss_g).abs()
    margin_rows.append(z.assign(method="gyro_64"))
    z = ratio.query("method == 'ratio' and device == 'none'").copy()
    z["calibration_margin"] = (z.residual.abs() - (z.residual + np.log(G)).abs()).abs()
    margin_rows.append(z[KEY + ["calibration_margin"]].assign(method="fixed_ratio"))
    d = d.merge(pd.concat(margin_rows), on=KEY + ["method"], how="left", validate="one_to_one")
    write(d, "batch_outcomes.csv")
    return d, candidates


def summarize(d):
    keys = ["domain", "batch", "condition", "method"]
    def stats(g):
        return dict(batches=len(g), windows=int(g.n.sum()), unit_errors=int(g.unit_error.sum()),
                    classification_errors=int(g.errors.sum()), accuracy=float(g.hits.sum()/g.n.sum()),
                    batch_equal_error_rate=float(g.error_rate.mean()),
                    documented_hits=int(g.documented_hits.sum()),
                    normalization_gain_hits=int(g.normalization_gain_hits.sum()),
                    normalized_unit_hurts_batches=int((g.normalization_gain_hits < 0).sum()),
                    normalized_unit_helps_batches=int((g.normalization_gain_hits > 0).sum()))
    rows = [dict(zip(keys, ids), **stats(g)) for ids, g in d.groupby(keys)]
    external = d.query("domain != 'HAPT'")
    for ids, g in external.groupby(keys[1:]):
        rows.append(dict(domain="ALL_EXTERNAL_VIEWS", **dict(zip(keys[1:], ids)), **stats(g)))
    write(pd.DataFrame(rows), "holdout_summary.csv")

    # Candidate choices can be physically wrong yet classify more held-out windows correctly.
    wrong = d[d.unit_error].copy()
    rows = []
    for ids, g in wrong.groupby(["domain", "batch", "condition", "method"]):
        rows.append(dict(zip(keys, ids), wrong_unit_batches=len(g),
                         wrong_but_task_better=int((g.normalization_gain_hits < 0).sum()),
                         wrong_and_task_worse=int((g.normalization_gain_hits > 0).sum()),
                         wrong_and_task_tied=int((g.normalization_gain_hits == 0).sum()),
                         normalization_net_gain=int(g.normalization_gain_hits.sum())))
    write(pd.DataFrame(rows), "unit_task_discordance.csv")


def mixture_expectations(d):
    external = d.query("domain != 'HAPT'")
    join = ["domain", "person", "batch", "method"]
    si = external.query("condition == 'native_SI'")
    g = external.query("condition == 'artificial_g'")
    pairs = si.merge(g, on=join, validate="one_to_one", suffixes=("_si", "_g"))
    assert len(pairs) * 2 == len(external)
    assert (pairs.n_si == pairs.n_g).all()
    assert (pairs.documented_hits_si == pairs.documented_hits_g).all()
    records = []
    for batch, b in pairs.groupby("batch"):
        for domain, q in [("ALL_EXTERNAL_VIEWS", b), *b.groupby("domain")]:
            for method, rows in q.groupby("method"):
                n = rows.n_si.sum()
                for p in MIXTURES:
                    error = (1-p)*rows.errors_si + p*rows.errors_g
                    unit_error = (1-p)*rows.unit_error_si.astype(float) + p*rows.unit_error_g.astype(float)
                    records.append(dict(domain=domain, batch=batch, method=method, p_g=p,
                                        batches=len(rows), windows=int(n),
                                        expected_unit_errors=float(unit_error.sum()),
                                        expected_classification_errors=float(error.sum()),
                                        expected_error_rate=float(error.sum()/n),
                                        expected_batch_equal_error_rate=float((error/rows.n_si).mean())))
    write(pd.DataFrame(records), "mixture_expected.csv")
    return pairs


def review_queues(pairs):
    records, examples = [], []
    methods = ["source_RMS", "BN", "gyro_64", "fixed_ratio"]
    names = ["random", "calibration_margin", "oracle_unit_error_first", "oracle_task_gain_first"]
    b = pairs.query("batch == 'random32'")
    reference = b.query("method == 'source_RMS'").sort_values(["domain", "person"])
    n_batch = len(reference)
    assert n_batch == 23
    base_n = reference.n_si.to_numpy()
    total_n = base_n.sum()
    rng = np.random.default_rng(SEED)
    uniforms = rng.random((len(MIXTURES), N_SIM, n_batch))
    permutations = np.array([[rng.permutation(n_batch) for _ in range(N_SIM)] for _ in MIXTURES])
    for pi, p in enumerate(MIXTURES):
        is_g = uniforms[pi] < p
        for method in methods:
            m = b.query("method == @method").sort_values(["domain", "person"])
            assert list(zip(m.domain, m.person)) == list(zip(reference.domain, reference.person))
            errors = np.where(is_g, m.errors_g.to_numpy(), m.errors_si.to_numpy())
            gains = np.where(is_g, m.normalization_gain_hits_g.to_numpy(), m.normalization_gain_hits_si.to_numpy())
            unit_errors = np.where(is_g, m.unit_error_g.to_numpy(), m.unit_error_si.to_numpy()).astype(int)
            margin = np.where(is_g, m.calibration_margin_g.to_numpy(), m.calibration_margin_si.to_numpy())
            assert np.isfinite(margin).all()
            orders = {
                "random": permutations[pi],
                "calibration_margin": np.argsort(margin, axis=1, kind="stable"),
                "oracle_unit_error_first": np.array([np.lexsort((np.arange(n_batch), margin[t], -unit_errors[t])) for t in range(N_SIM)]),
                "oracle_task_gain_first": np.argsort(-gains, axis=1, kind="stable"),
            }
            for policy in names:
                order = orders[policy]
                chosen_gain = np.take_along_axis(gains, order, axis=1)
                fixed_unit = np.take_along_axis(unit_errors, order, axis=1)
                task_curve = errors.sum(1)[:, None] - np.c_[np.zeros(N_SIM), np.cumsum(chosen_gain, axis=1)]
                unit_curve = unit_errors.sum(1)[:, None] - np.c_[np.zeros(N_SIM), np.cumsum(fixed_unit, axis=1)]
                assert (unit_curve[:, -1] == 0).all()
                documented_errors = (m.n_si - m.documented_hits_si).sum()
                assert (task_curve[:, -1] == documented_errors).all()
                for k in range(n_batch+1):
                    records.append(dict(p_g=p, method=method, policy=policy, reviewed_batches=k,
                                        total_batches=n_batch, windows=int(total_n), simulations=N_SIM,
                                        mean_unit_errors=float(unit_curve[:, k].mean()),
                                        mean_task_errors=float(task_curve[:, k].mean()),
                                        mean_task_error_rate=float(task_curve[:, k].mean()/total_n),
                                        task_errors_p05=float(np.quantile(task_curve[:, k], .05)),
                                        task_errors_p95=float(np.quantile(task_curve[:, k], .95))))
                if p in [.5, 1.]:
                    for rank, j in enumerate(order[0], 1):
                        examples.append(dict(p_g=p, simulation=0, method=method, policy=policy,
                                             rank=rank, domain=m.iloc[j].domain, person=m.iloc[j].person,
                                             received="artificial_g" if is_g[0,j] else "native_SI",
                                             unit_error=int(unit_errors[0,j]), calibration_margin=float(margin[0,j]),
                                             task_error_change_if_normalized=int(-gains[0,j]),
                                             windows=int(base_n[j])))
    write(pd.DataFrame(records), "review_budget_simulation.csv")
    write(pd.DataFrame(examples), "review_order_examples.csv")


def paired_window_analysis(d):
    raw = pd.read_csv(CYCLE / "argument/unit_external/predictions.csv.gz", dtype={"user": str})
    cal = pd.read_csv(CYCLE / "experiment/unit_choice/calibration_rows.csv.gz", dtype={"person": str})
    hapt = pd.read_csv(CYCLE / "design/unit_transfer/paired_predictions.csv.gz", dtype={"subject": str})
    hapt = hapt.query("source_split == 'test'").copy()
    hapt["domain"] = "HAPT"
    hapt = hapt.rename(columns={"subject": "user", "pred_g": "small", "pred_si": "si"})
    hapt["row_id"] = hapt.user + ":" + hapt.window_in_person.astype(str)
    raw["row_id"] = raw.csv_row_zero_based.astype(str)
    full = pd.concat([raw, hapt], ignore_index=True)
    assert not full.duplicated(["domain", "row_id", "model"]).any()
    assert (full.groupby(["domain", "row_id"]).model.nunique() == 6).all()
    assert (full.groupby(["domain", "row_id"]).truth.nunique() == 1).all()

    def stats(q):
        a, b = q.small == q.truth, q.si == q.truth
        return dict(windows=len(q), g_correct=int(a.sum()), si_correct=int(b.sum()),
                    correction_rescued=int((~a & b).sum()), correction_harmed=int((a & ~b).sum()),
                    both_wrong_prediction_changed=int((~a & ~b & (q.small != q.si)).sum()),
                    net_correct_gain=int(b.sum()-a.sum()), gain_pp=float(100*(b.mean()-a.mean())))
    groups = []
    for (domain, model), r in full.groupby(["domain", "model"]):
        groups.append(dict(domain=domain, model=model, level="domain", person="all", truth="all", **stats(r)))
        for user, q in r.groupby("user"):
            groups.append(dict(domain=domain, model=model, level="person", person=user, truth="all", **stats(q)))
        for truth, q in r.groupby("truth"):
            groups.append(dict(domain=domain, model=model, level="class", person="all", truth=truth, **stats(q)))
        for (user, truth), q in r.groupby(["user", "truth"]):
            groups.append(dict(domain=domain, model=model, level="person_class", person=user, truth=truth, **stats(q)))
    intervention = pd.DataFrame(groups)
    intervention["class_name"] = intervention.truth.map(CLASSES).fillna("all")
    write(intervention, "crossmodel_intervention.csv")
    class_effects = intervention.query("level == 'class'").copy()
    class_effects["positive"] = class_effects.net_correct_gain > 0
    class_effects["negative"] = class_effects.net_correct_gain < 0
    class_effects["zero"] = class_effects.net_correct_gain == 0
    write(class_effects.groupby(["truth", "class_name"])[["positive", "negative", "zero"]]
          .sum().reset_index(), "class_effect_signs.csv")

    # Preserve the exact class transitions, including changes between two wrong labels.
    transition = full.groupby(["domain", "model", "truth", "small", "si"]).size().rename("windows").reset_index()
    transition = transition.rename(columns={"small": "prediction_g", "si": "prediction_si"})
    transition["class_name"] = transition.truth.map(CLASSES)
    write(transition, "crossmodel_confusion_transitions.csv")
    prediction_mix = []
    for (domain, model), q in full.groupby(["domain", "model"]):
        for condition, column in [("g", "small"), ("SI", "si")]:
            for label in range(6):
                count = int((q[column] == label).sum())
                prediction_mix.append(dict(domain=domain, model=model, condition=condition,
                                           predicted_class=label, class_name=CLASSES[label],
                                           predicted_windows=count, windows=len(q), fraction=count/len(q)))
    write(pd.DataFrame(prediction_mix), "crossmodel_prediction_mix.csv")

    # Exact choices applied to available g versus SI predictions. Native-SI overexpansion
    # lacks six-model per-window predictions and is deliberately excluded here.
    policy_rows, join_audit = [], []
    for domain in ["MotionSense", "RealWorld_waist", "HAPT"]:
        condition = "native_g" if domain == "HAPT" else "artificial_g"
        batches = ["release32"] if domain == "HAPT" else ["random32", "first32", "release32"]
        for batch in batches:
            choices = d.query("domain == @domain and condition == @condition and batch == @batch")
            for person, actions in choices.groupby("person"):
                q = full[full.domain == domain]
                if person != "all_test":
                    q = q[q.user == person]
                    cc = cal.query("domain == @domain and condition == @condition and batch == @batch and person == @person")
                    assert len(cc) == 32
                    q = q[~q.csv_row_zero_based.isin(cc.row)]
                else:
                    # release32 was drawn from validation participants, all scored here are test.
                    assert len(cal.query("domain == @domain and condition == @condition and batch == @batch and person == @person")) == 32
                for model, z in q.groupby("model"):
                    assert z.row_id.nunique() == len(z)
                    for row in actions.itertuples():
                        pred = z.si if row.choice == G else z.small
                        hits = int((pred == z.truth).sum())
                        assert len(z) == row.n
                        if model == BASE_MODEL:
                            assert hits == row.hits, (domain, person, batch, row.method, hits, row.hits)
                        policy_rows.append(dict(domain=domain, condition=condition, batch=batch, person=person,
                                                model=model, method=row.method, choice=row.choice,
                                                unit_correct=row.unit_correct, hits=hits, windows=len(z)))
                join_audit.append(dict(domain=domain, condition=condition, person=person, batch=batch,
                                       retained_windows=int(q.row_id.nunique()), models=q.model.nunique(),
                                       verification="all ResNet method hits exactly equal archived candidate results"))
    write(pd.DataFrame(policy_rows), "crossmodel_policy_outcomes.csv")
    write(pd.DataFrame(join_audit), "exact_window_join_audit.csv")


def main():
    d, candidates = load()
    summarize(d)
    pairs = mixture_expectations(d)
    review_queues(pairs)
    paired_window_analysis(d)
    primary = d.query("domain != 'HAPT' and batch == 'random32' and condition == 'native_SI' and method == 'documented'").copy()
    primary["collection"] = primary.domain.replace({"RealWorld_waist": "RealWorld", "RealWorld_thigh": "RealWorld"})
    source_files = [
        "experiment/unit_choice/candidate_scores.csv", "experiment/unit_choice/decisions.csv",
        "experiment/unit_choice/calibration_rows.csv.gz", "argument/gyro_reference/decisions.csv",
        "argument/gyro_reference/ratio_decisions.csv", "argument/unit_external/predictions.csv.gz",
        "design/unit_transfer/paired_predictions.csv.gz",
    ]
    audit = {
        "source_candidate_pairs": len(candidates)//2,
        "policy_batch_outcomes": len(d),
        "methods": sorted(d.method.unique()),
        "primary_external_batch_views": len(primary),
        "external_views": primary.domain.nunique(),
        "external_collections": primary.collection.nunique(),
        "primary_external_distinct_collection_persons": len(primary[["collection", "person"]].drop_duplicates()),
        "primary_windows": int(primary.n.sum()),
        "source_sha256": {file: hashlib.sha256((CYCLE/file).read_bytes()).hexdigest() for file in source_files},
        "queue_simulations_per_mixture": N_SIM,
        "seed": SEED,
        "uncertainty_bands": "5th and 95th workload-simulation percentiles, not statistical confidence intervals",
        "not_identifiable": [
            "HAPT native-SI overexpansion predictions are absent; no HAPT two-condition mixture.",
            "Six-model native-SI overexpansion predictions are absent; only existing ResNet candidate counts support that direction.",
            "HAPT random32/first32 global calibration-row to window_in_person mapping is absent; no guessed window-level join.",
            "HAR-PMD/RIDI/OxIOD/HHAR records do not match these saved classifier predictions; no cross-study hard join.",
            "No deployable target-loss predictor or actual human review time/error is established."
        ],
    }
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
