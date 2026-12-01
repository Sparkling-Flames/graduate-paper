"""Exploratory, dataset-held-out unit classification and review ranking.

Reads archived 96-second features; no target labels enter fitting or ranking.
Run from repository root: python studies/journal_expansion_20261201/reliability/run.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "results"
SEED = 917
BASES = ("paired_ratio", "separate_medians", "acc_q75")
FOLDERS = {
    "RIDI": ROOT / "studies/journal96/ridi_results",
    "OxIOD": ROOT / "studies/journal96/oxiod_results",
    "HAR-PMD": ROOT / "studies/journal96/har_pmd/results",
}
FEATURES = {"LR_ratio": ["ratio"], "LR_ratio_gyro": ["ratio", "gyro_log_rms"],
            "LDA_ratio_gyro": ["ratio", "gyro_log_rms"], "Tree_ratio_gyro": ["ratio", "gyro_log_rms"]}
POINTS = {"primary_13_of_17": 13 / 17, **{f"coverage_{p}": p / 100 for p in (50, 60, 70, 80, 90, 100)}}


def count_at(fraction: float, n: int) -> int:
    return int(np.floor(fraction * n + 0.5))


def load_frames() -> pd.DataFrame:
    parts = []
    for domain, folder in FOLDERS.items():
        d = pd.read_csv(folder / "decisions.csv", dtype={"person": "string", "device": "string"})
        d = d[d.policy.eq("forced")].copy()
        q = d[d.method.eq("paired_ratio")][["record", "encoding", "person", "device", "native", "low_motion", "gyro_log_rms"]].copy()
        for name in BASES:
            sub = d[d.method.eq(name)][["record", "encoding", "stat", "source_ref", "distance", "agree_subgroups", "choice"]]
            sub = sub.rename(columns={c: f"{name}_{c}" for c in sub.columns if c not in ("record", "encoding")})
            q = q.merge(sub, on=["record", "encoding"], validate="one_to_one")
        q["ratio"] = q.paired_ratio_stat
        q["acc_log_rms_median"] = q.separate_medians_stat + q.gyro_log_rms
        q["domain"] = domain
        q["y_g"] = q.encoding.eq("g").astype(int)
        q["record_group"] = domain + ":" + q.record
        q["activity"] = "unknown"
        if domain == "HAR-PMD":
            m = pd.read_csv(ROOT / "studies/journal96/har_pmd/members.csv")
            q = q.drop(columns="activity").merge(m[["record", "activity", "environment"]], on="record", validate="many_to_one")
        else:
            q["environment"] = "unknown"
        # Match the existing queue exactly: one shared identifier-based random ticket.
        q = q.sort_values(["record", "encoding"]).reset_index(drop=True)
        q["ticket"] = np.random.default_rng(SEED).permutation(len(q))
        assert q.groupby("record").encoding.nunique().eq(2).all()
        pair = q.pivot(index="record", columns="encoding", values="ratio")
        assert np.allclose(pair.SI - pair.g, np.log(9.80665), atol=1e-9)
        parts.append(q)
    return pd.concat(parts, ignore_index=True)


def weights_for(train: pd.DataFrame) -> np.ndarray:
    grouping = "weight_group" if "weight_group" in train else "domain"
    w = 1.0 / train.groupby(grouping)[grouping].transform("size").to_numpy()
    return w / w.mean()


def predict_model(name: str, train: pd.DataFrame, test: pd.DataFrame):
    cols = FEATURES[name]
    w = weights_for(train)
    y = train.y_g.to_numpy()
    scaler = StandardScaler().fit(train[cols], sample_weight=w)
    x = scaler.transform(train[cols])
    xt = scaler.transform(test[cols])
    desc = {"features": cols, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "training_rows": len(train), "training_records": train.record_group.nunique(),
            "training_domains": sorted(train.domain.unique().tolist()),
            "train_gyro_log_min": float(train.gyro_log_rms.min()),
            "train_gyro_log_max": float(train.gyro_log_rms.max())}
    if name.startswith("LR"):
        model = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(x, y, sample_weight=w)
        p = model.predict_proba(xt)[:, 1]
        desc.update(coef_standardized=model.coef_.ravel().tolist(), intercept=float(model.intercept_[0]))
    elif name.startswith("LDA"):
        means = [np.average(x[y == c], axis=0, weights=w[y == c]) for c in (0, 1)]
        centered = x - np.asarray(means)[y]
        cov = (centered.T * w) @ centered / w.sum()
        cov = 0.9 * cov + 0.1 * np.diag(np.diag(cov)) + np.eye(len(cols)) * 1e-10
        coef = np.linalg.solve(cov, means[1] - means[0])
        prior = np.bincount(y, weights=w) / w.sum()
        intercept = -0.5 * (means[1] + means[0]) @ coef + np.log(prior[1] / prior[0])
        p = expit(xt @ coef + intercept)
        desc.update(coef_standardized=coef.tolist(), intercept=float(intercept), covariance=cov.tolist(), shrinkage=0.1)
    else:
        model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=SEED).fit(x, y, sample_weight=w)
        p = model.predict_proba(xt)[:, 1]
        desc["tree_standardized"] = export_text(model, feature_names=cols)
    return p, desc


def predictions(data: pd.DataFrame, source_train: pd.DataFrame | None = None):
    parts, fits = [], []
    for domain in FOLDERS:
        test = data[data.domain.eq(domain)].copy()
        train = data[~data.domain.eq(domain)].copy() if source_train is None else source_train.copy()
        assert not set(test.record_group) & set(train.record_group)
        for name in BASES:
            for gate in (False, True):
                q = test.copy()
                q["method"] = name + ("_low_gate" if gate else "")
                q["choice_convert"] = q[f"{name}_choice"].eq("convert")
                q["p_g"] = np.nan
                q["confidence"] = np.nan
                q["eligible"] = ~q.low_motion if gate else True
                q["sort1"] = -q[f"{name}_agree_subgroups"]
                q["sort2"] = q[f"{name}_distance"]
                q["original_fixed_accept"] = q[f"{name}_agree_subgroups"].eq(4) & q[f"{name}_distance"].le(np.log(2))
                parts.append(q)
        for name in FEATURES:
            p, desc = predict_model(name, train, test)
            fits.append({"test_domain": domain, "method": name, **desc})
            for gate in ((False, True) if name == "LR_ratio_gyro" else (False,)):
                q = test.copy()
                q["method"] = name + ("_low_gate" if gate else "")
                q["choice_convert"] = p >= 0.5
                q["p_g"] = p
                q["confidence"] = np.maximum(p, 1 - p)
                q["eligible"] = ~q.low_motion if gate else True
                q["sort1"] = -q.confidence
                q["sort2"] = 0.0
                q["original_fixed_accept"] = False
                parts.append(q)
    pred = pd.concat(parts, ignore_index=True)
    pred["wrong"] = pred.choice_convert.ne(pred.y_g.astype(bool))
    ranked = []
    for (_, _), q in pred.groupby(["domain", "method"], sort=False):
        q = q.sort_values(["eligible", "sort1", "sort2", "ticket"], ascending=[False, True, True, True]).copy()
        q["rank"] = np.arange(1, len(q) + 1)
        q["available"] = q.eligible.sum()
        q["primary_requested_k"] = count_at(13 / 17, len(q))
        q["selected_primary"] = q.eligible & q["rank"].le(q.primary_requested_k)
        ranked.append(q)
    return pd.concat(ranked, ignore_index=True), fits


def counts(q: pd.DataFrame, selected: np.ndarray) -> dict:
    selected = np.asarray(selected, dtype=bool)
    si = q.encoding.eq("SI").to_numpy()
    err = q.wrong.to_numpy()
    auto = int(selected.sum())
    return {"submissions": len(q), "records": q.record_group.nunique(), "automatic": auto,
            "review": len(q) - auto, "si_automatic": int((selected & si).sum()),
            "g_automatic": int((selected & ~si).sum()), "si_wrong": int((selected & si & err).sum()),
            "g_wrong": int((selected & ~si & err).sum()), "wrong": int((selected & err).sum()),
            "coverage": auto / len(q), "auto_error": float((selected & err).sum() / auto) if auto else np.nan,
            "submission_error": float((selected & err).mean())}


def curves(pred):
    parts = []
    for (domain, method), q in pred.groupby(["domain", "method"]):
        q = q.sort_values("rank")
        n, eligible = len(q), int(q.eligible.sum())
        request = np.arange(n + 1)
        actual = np.minimum(request, eligible)
        d = {"domain": domain, "method": method, "requested_k": request, "automatic": actual,
             "unmet_slots": request - actual, "submissions": n, "review": n - actual,
             "coverage": actual / n}
        si, err = q.encoding.eq("SI").to_numpy(), q.wrong.to_numpy()
        for key, v in (("si_automatic", si), ("g_automatic", ~si), ("si_wrong", si & err), ("g_wrong", ~si & err)):
            cumulative = np.r_[0, np.cumsum(v)]
            d[key] = cumulative[actual]
        t = pd.DataFrame(d)
        t["wrong"] = t.si_wrong + t.g_wrong
        t["auto_error"] = t.wrong / t.automatic.replace(0, np.nan)
        t["submission_error"] = t.wrong / n
        parts.append(t)
    full = pd.concat(parts, ignore_index=True)
    points = []
    for (domain, method), q in full.groupby(["domain", "method"]):
        for name, fraction in POINTS.items():
            k = count_at(fraction, int(q.submissions.iloc[0]))
            points.append(q[q.requested_k.eq(k)].assign(point=name))
    return full, pd.concat(points, ignore_index=True)


def group_results(pred):
    rows = []
    for (domain, method), q in pred.groupby(["domain", "method"]):
        for dim in ("person", "device", "low_motion", "activity"):
            for level, x in q.groupby(dim, dropna=False):
                rows.append({"domain": domain, "method": method, "dimension": dim,
                             "level": str(level) if pd.notna(level) else "unknown",
                             **counts(x, x.selected_primary)})
    return pd.DataFrame(rows)


def person_pairs(groups):
    people = groups[groups.dimension.eq("person")].copy()
    rows = []
    for (domain, level), q in people.groupby(["domain", "level"]):
        for baseline in ("paired_ratio", "acc_q75"):
            b = q[q.method.eq(baseline)].iloc[0]
            for _, a in q.iterrows():
                if a.method == baseline:
                    continue
                rows.append({"domain": domain, "person": level, "method": a.method, "baseline": baseline,
                             "submissions": int(a.submissions), "automatic": int(a.automatic),
                             "baseline_automatic": int(b.automatic), "si_errors_saved": int(b.si_wrong - a.si_wrong),
                             "g_errors_saved": int(b.g_wrong - a.g_wrong), "errors_saved": int(b.wrong - a.wrong),
                             "submission_error_reduction": (b.wrong - a.wrong) / a.submissions})
    return pd.DataFrame(rows)


def confidence_audit(pred):
    rows = []
    for (domain, method), q in pred.groupby(["domain", "method"]):
        if q.confidence.notna().any():
            for level in (0.90, 0.95, 0.99):
                high = q.confidence.ge(level)
                for scope, chosen in (("all", q), ("low_motion", q[q.low_motion])):
                    if len(chosen):
                        raw_high = chosen.confidence.ge(level)
                        c = counts(chosen, raw_high & chosen.eligible)
                        rows.append({"domain": domain, "method": method, "scope": scope,
                                     "confidence_cut": level,
                                     "scored_high_before_gate": int(raw_high.sum()),
                                     "wrong_scored_high_before_gate": int((raw_high & chosen.wrong).sum()),
                                     "wrong_high_excluded_by_gate": int((raw_high & chosen.wrong & ~chosen.eligible).sum()),
                                     **c})
    return pd.DataFrame(rows)


def support_audit(pred, fits):
    rows = []
    for domain, te in pred.groupby("domain"):
        fit = next(f for f in fits if f["test_domain"] == domain)
        lo, hi = fit["train_gyro_log_min"], fit["train_gyro_log_max"]
        for method, q in te.groupby("method"):
            for scope, t in (("all", q), ("selected", q[q.selected_primary]),
                             ("selected_errors", q[q.selected_primary & q.wrong])):
                rows.append({"domain": domain, "method": method, "scope": scope, "n": len(t),
                             "train_gyro_min_rad_s": np.exp(lo), "train_gyro_max_rad_s": np.exp(hi),
                             "target_below_min": int(t.gyro_log_rms.lt(lo).sum()),
                             "target_above_max": int(t.gyro_log_rms.gt(hi).sum())})
    return pd.DataFrame(rows)


def write_results(data, pred, fits, out):
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "input_features.csv.gz", index=False)
    pred.to_csv(out / "paired_predictions_and_ranks.csv.gz", index=False)
    (out / "fitted_models.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
    curve, points = curves(pred)
    curve.to_csv(out / "risk_coverage_all_k.csv.gz", index=False)
    points.to_csv(out / "working_points.csv", index=False)
    primary = points[points.point.eq("primary_13_of_17")]
    primary.to_csv(out / "primary_results.csv", index=False)
    groups = group_results(pred)
    groups.to_csv(out / "primary_subgroups.csv", index=False)
    pairs = person_pairs(groups)
    pairs.to_csv(out / "primary_person_pairs.csv", index=False)
    summaries = pairs.groupby(["domain", "method", "baseline"]).agg(
        identifiers=("person", "size"), benefit=("errors_saved", lambda x: int((x > 0).sum())),
        tie=("errors_saved", lambda x: int((x == 0).sum())), harm=("errors_saved", lambda x: int((x < 0).sum())),
        total_saved=("errors_saved", "sum"), equal_identifier_reduction=("submission_error_reduction", "mean"))
    summaries.to_csv(out / "primary_person_summary.csv")
    confidence_audit(pred).to_csv(out / "high_confidence_errors.csv", index=False)
    support_audit(pred, fits).to_csv(out / "gyro_support_audit.csv", index=False)
    pred[pred.wrong & (pred.selected_primary | pred.confidence.ge(.95) | pred.original_fixed_accept)].to_csv(
        out / "error_cases.csv.gz", index=False)
    # Verify the unchanged baseline reproduces the archived main queue exactly.
    expected = {"RIDI": (80, 0, 0), "OxIOD": (130, 2, 0), "HAR-PMD": (2000, 0, 25)}
    for domain, numbers in expected.items():
        r = primary[(primary.domain == domain) & (primary.method == "paired_ratio")].iloc[0]
        assert (r.automatic, r.si_wrong, r.g_wrong) == numbers, (domain, r.to_dict())
    assert pred.groupby(["domain", "method", "record"]).encoding.nunique().eq(2).all()
    print(primary[["domain", "method", "requested_k", "automatic", "si_wrong", "g_wrong", "wrong", "unmet_slots"]].to_string(index=False))
    return primary


def main():
    data = load_frames()
    pred, fits = predictions(data)
    write_results(data, pred, fits, OUT)


if __name__ == "__main__":
    main()
