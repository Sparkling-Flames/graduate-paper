"""Post hoc, no-retraining audit of archived native unit decisions and disagreement."""
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = []


def read(path):
    p = ROOT / path
    INPUTS.append(p)
    return pd.read_csv(p)


def paired(frame, keys, truth_col, group_col, ticket_col):
    cols = keys + [truth_col, group_col, ticket_col, "convert", "agree", "distance"]
    cols = list(dict.fromkeys(cols))
    a = frame[frame.method.eq("acc_tree")][cols].rename(columns={
        "convert": "acc_convert", "agree": "acc_agree", "distance": "acc_distance"})
    d = frame[frame.method.eq("dual_tree")][keys + ["convert", "agree", "distance"]].rename(columns={
        "convert": "dual_convert", "agree": "dual_agree", "distance": "dual_distance"})
    out = a.merge(d, on=keys, validate="one_to_one")
    out["truth"] = out[truth_col]
    out["group"] = out[group_col].astype(str)
    out["ticket"] = out[ticket_col]
    out["known"] = out.truth.isin(["SI", "g"])
    out["acc_wrong"] = out.acc_convert.ne(out.truth.eq("g")) & out.known
    out["dual_wrong"] = out.dual_convert.ne(out.truth.eq("g")) & out.known
    out["agree_models"] = out.acc_convert.eq(out.dual_convert)
    out["record_key"] = out[keys].astype(str).agg("|".join, axis=1)
    assert out.record_key.is_unique
    return out


def datasets():
    inv = read("studies/imu_intake_audit/export/native_inventory.csv")
    phone_map = pd.read_csv(HERE / "phone_person_map.csv")
    watch_map = pd.read_csv(HERE / "watch_person_map.csv")
    phone_inv = inv[inv.corpus.eq("ThreePositions")].sort_values("file")
    assert len(phone_map) == len(phone_inv) == 646
    assert phone_map.activity.tolist() == phone_inv.activity.tolist()
    maps = pd.concat([phone_map.assign(corpus="ThreePositions"), watch_map.assign(corpus="MoveSmart")])
    pr = read("studies/imu_intake_audit/export/native_predictions.csv").query("seconds == 12")
    pr = pr.merge(inv, on=["corpus", "file"], validate="many_to_one")
    pr = pr.merge(maps[["corpus", "file", "person_order"]], on=["corpus", "file"], validate="many_to_one")
    pr["convert"] = pr.unit.eq("g")
    for corpus, df in pr.groupby("corpus"):
        yield corpus + "_native", paired(df, ["file"], "evidence", "person_order", "file")
        if corpus == "ThreePositions":
            strict = df.copy()
            strict["strict_truth"] = strict.evidence.where(strict.gyro_evidence.eq("rad/s"), "unresolved")
            yield corpus + "_native_strict", paired(strict, ["file"], "strict_truth", "person_order", "file")
    e = read("studies/imu_intake_audit/extrasensory/native_decisions.csv")
    e["truth"] = np.where(e.platform.eq("iphone"), "g", "SI")
    assert e.wrong.eq(e.convert.ne(e.platform.eq("iphone"))).all()
    yield "ExtraSensory_native", paired(e, ["person_order"], "truth", "person_order", "ticket")

    broad = read("studies/imu_validation_dec/slow/decisions.csv.gz")
    broad = broad.query("corpus == 'BROAD' and seconds == 12").copy()
    keys = ["record", "phase", "encoding"]
    tickets = broad[keys].drop_duplicates().sort_values(keys)
    tickets["ticket"] = np.random.default_rng(917).permutation(len(tickets))
    broad = broad.merge(tickets, on=keys, validate="many_to_one")
    yield "BROAD_12s_paired", paired(broad, keys, "encoding", "record", "ticket")

    shl = read("studies/codex7_20261201/external/learned_decisions.csv")
    historical = read("studies/codex7_20261201/waveform_predictions.csv.gz")
    shl["target"] = "SHL"
    both = pd.concat([shl, historical], ignore_index=True)
    assert both.wrong.eq(both.p_g.gt(.5).ne(both.g.eq(1))).all()
    for (target, source), frame in both.groupby(["target", "source"]):
        frame = frame.copy()
        frame["method"] = frame.sensors.map({"acc": "acc_tree", "dual": "dual_tree"})
        frame["convert"] = frame.p_g.gt(.5)
        frame["encoding"] = np.where(frame.g.eq(1), "g", "SI")
        frame["agree"] = frame.agreement
        frame["distance"] = -frame.margin
        yield f"{target}_96s_paired_{source}", paired(frame, ["record", "g"], "encoding", "person", "ticket")


def row_summary(name, df, chosen, policy, fraction, planned):
    sel = df.loc[chosen]
    err = int(sel.dual_wrong.sum())
    unknown = int((~sel.known).sum())
    return dict(dataset=name, policy=policy, fraction=fraction, target=len(df),
        planned_auto=planned, actual_auto=len(sel), unfilled=planned-len(sel),
        known_total=int(df.known.sum()), known_auto=int(sel.known.sum()), unknown_auto=unknown,
        known_errors=err, si_magnified=int((sel.dual_wrong & sel.truth.eq("SI")).sum()),
        g_missed=int((sel.dual_wrong & sel.truth.eq("g")).sum()),
        risk_lower=err/len(sel) if len(sel) else np.nan,
        risk_upper=(err+unknown)/len(sel) if len(sel) else np.nan)


def main():
    overlap, working, cluster, detail, selection = [], [], [], [], []
    for name, df in datasets():
        df = df.reset_index(drop=True)
        k = df[df.known]
        overlap.append(dict(dataset=name, total=len(df), known=len(k), unknown=len(df)-len(k),
            groups=k.group.nunique(), acc_errors=int(k.acc_wrong.sum()), dual_errors=int(k.dual_wrong.sum()),
            acc_only_error=int((k.acc_wrong & ~k.dual_wrong).sum()),
            dual_only_error=int((~k.acc_wrong & k.dual_wrong).sum()),
            both_wrong=int((k.acc_wrong & k.dual_wrong).sum()),
            both_right=int((~k.acc_wrong & ~k.dual_wrong).sum()),
            agree_capacity=int(df.agree_models.sum()),
            agree_known=int((df.agree_models & df.known).sum()),
            agree_known_errors=int((df.agree_models & df.dual_wrong).sum())))
        ordered = df.sort_values(["dual_agree", "dual_distance", "ticket"], ascending=[False, True, True])
        conflict_last = df.sort_values(["agree_models", "dual_agree", "dual_distance", "ticket"],
                                      ascending=[False, False, True, True])
        hard = ordered[ordered.agree_models]
        for fraction in (13/17, .90, .95, 1.):
            planned = round(len(df)*fraction)
            reference_ids = set(ordered.iloc[:planned].index)
            for policy, ranking in (("dual_original", ordered), ("disagreement_last", conflict_last),
                                    ("disagreement_abstain", hard)):
                chosen = ranking.iloc[:planned].index
                working.append(row_summary(name, df, chosen, policy, fraction, planned))
                selected_ids = set(chosen)
                common = df.loc[sorted(reference_ids & selected_ids)]
                removed = df.loc[sorted(reference_ids - selected_ids)]
                added = df.loc[sorted(selected_ids - reference_ids)]
                selection.append(dict(dataset=name, policy=policy, fraction=fraction,
                    original_auto=len(reference_ids), new_auto=len(selected_ids),
                    common_auto=len(common), common_known_errors=int(common.dual_wrong.sum()),
                    removed_auto=len(removed), added_auto=len(added),
                    removed_known_errors=int(removed.dual_wrong.sum()), added_known_errors=int(added.dual_wrong.sum()),
                    removed_unknown=int((~removed.known).sum()), added_unknown=int((~added.known).sum()),
                    decisions_changed=0))
        counts = k.groupby("group").agg(n=("truth", "size"), acc=("acc_wrong", "sum"), dual=("dual_wrong", "sum"))
        counts["saved"] = counts.acc - counts.dual
        better, worse = int(counts.saved.gt(0).sum()), int(counts.saved.lt(0).sum())
        rng = np.random.default_rng(20261202)
        ix = rng.integers(0, len(counts), size=(20000, len(counts)))
        n, delta = counts.n.to_numpy(), counts.saved.to_numpy()
        replicated = delta[ix].sum(1)/n[ix].sum(1)
        equal_group = (delta/n)[ix].mean(1)
        group_type = ("physical_trial_one_hardware_setup" if name.startswith("BROAD") else
                      "record_prefix_not_verified_person" if name.startswith("RIDI") else
                      "recorded_person_or_unknown_bundle" if name.startswith("OxIOD") else "person")
        cluster.append(dict(dataset=name, group_type=group_type, groups=len(counts),
            better=better, worse=worse, tied=int(counts.saved.eq(0).sum()),
            record_weighted_reduction=float(delta.sum()/n.sum()),
            cluster_bootstrap_low=float(np.quantile(replicated,.025)),
            cluster_bootstrap_high=float(np.quantile(replicated,.975)),
            equal_group_reduction=float((delta/n).mean()),
            equal_group_low=float(np.quantile(equal_group,.025)),
            equal_group_high=float(np.quantile(equal_group,.975)),
            sign_test_two_sided=binomtest(better, better+worse, .5).pvalue if better+worse else 1.,
            max_one_group_saved=int(counts.saved.max()), min_one_group_saved=int(counts.saved.min())))
        detail.append(df.assign(dataset=name)[["dataset", "record_key", "group", "truth", "known", "acc_convert",
              "dual_convert", "acc_wrong", "dual_wrong", "agree_models", "dual_agree", "dual_distance", "ticket"]])
    pd.DataFrame(overlap).to_csv(HERE/"error_overlap.csv", index=False)
    working = pd.DataFrame(working)
    working.to_csv(HERE/"disagreement_working_points.csv", index=False)
    pd.DataFrame(cluster).to_csv(HERE/"cluster_sensitivity.csv", index=False)
    pd.DataFrame(selection).to_csv(HERE/"selection_changes.csv", index=False)
    pd.concat(detail).to_csv(HERE/"paired_decisions.csv.gz", index=False)

    inv = read("studies/imu_intake_audit/export/native_inventory.csv").query("corpus == 'ThreePositions'")
    p = read("studies/imu_intake_audit/export/native_predictions.csv").query("corpus == 'ThreePositions' and seconds == 12")
    p = p.merge(inv, on=["corpus", "file"], validate="many_to_one")
    rows = []
    for threshold in (1.5, 2., 3.):
        for gyro_required in (False, True):
            supported = p.best_factor.eq(1) & p.gravity_unit.eq("SI") & p.separation.ge(threshold)
            if gyro_required:
                supported &= p.gyro_evidence.eq("rad/s")
            for method, g in p.groupby("method"):
                good = supported.loc[g.index]
                rows.append(dict(acceleration_threshold=threshold, gyro_required=gyro_required,
                    method=method, eligible_files=g.file.nunique(), adjudicated=int(good.sum()),
                    si_magnified=int((g.unit.eq("g") & good).sum()),
                    unknown=int((~good).sum()), unknown_predicted_g=int((g.unit.eq("g") & ~good).sum())))
    pd.DataFrame(rows).to_csv(HERE/"physical_evidence_sensitivity.csv", index=False)
    phone = inv[inv.eligible_12].copy()
    phone["acceleration_known"] = phone.evidence.eq("SI")
    phone["joint_known"] = phone.acceleration_known & phone.gyro_evidence.eq("rad/s")
    phone.groupby("activity").agg(eligible=("file", "size"), acceleration_known=("acceleration_known", "sum"),
        joint_known=("joint_known", "sum")).to_csv(HERE/"phone_adjudication_by_activity.csv")
    phone_preds = p[p.method.isin(["acc_tree", "dual_tree"])].copy()
    phone_preds["adjudicated"] = phone_preds.evidence.eq("SI")
    phone_preds["predict_g"] = phone_preds.unit.eq("g")
    phone_preds.groupby(["method", "adjudicated"]).agg(files=("file", "size"), predict_g=("predict_g", "sum"),
        predict_g_fraction=("predict_g", "mean")).to_csv(HERE/"phone_adjudication_selection.csv")
    inventory = read("studies/imu_intake_audit/export/native_inventory.csv")
    lengths = inventory.groupby("corpus").agg(files=("file", "size"), eligible_12=("eligible_12", "sum"),
                    eligible_24=("eligible_24", "sum"), eligible_96=("eligible_96", "sum"))
    lengths.to_csv(HERE/"native_length_coverage.csv")
    coverage = []
    for corpus, row in lengths.iterrows():
        eligible = int(row.eligible_12)
        auto = round(eligible*13/17)
        coverage.append(dict(dataset=corpus, protocol_seconds=12, delivered_streams=int(row.files),
            eligible_streams=eligible, automatic=auto, eligibility=eligible/row.files,
            end_to_end_auto=auto/row.files, within_eligible_auto=auto/eligible if eligible else np.nan))
    extra = read("studies/imu_intake_audit/extrasensory/raw_evidence.csv").query("selection == 'opening'").copy()
    extra["eligible"] = extra.common_12s & extra.source_ratio_supported & extra.gravity_scale_supported
    extra.groupby("platform").agg(delivered=("person_order", "size"), eligible=("eligible", "sum"),
        eligibility=("eligible", "mean")).to_csv(HERE/"extrasensory_platform_eligibility.csv")
    extra_auto = round(extra.eligible.sum()*13/17)
    coverage.append(dict(dataset="ExtraSensory", protocol_seconds=12, delivered_streams=len(extra),
        eligible_streams=int(extra.eligible.sum()), automatic=extra_auto, eligibility=extra.eligible.mean(),
        end_to_end_auto=extra_auto/len(extra), within_eligible_auto=extra_auto/extra.eligible.sum()))
    dsa = read("studies/imu_intake_audit/platform/recordings.csv.gz")
    dsa = dsa[dsa.duplicate_of.isna()]
    assert len(dsa) == 3996
    dsa_n = int(dsa.status.eq("eligible").sum())
    dsa_auto = round(dsa_n*13/17)
    coverage.append(dict(dataset="DSA", protocol_seconds=96, delivered_streams=len(dsa),
        eligible_streams=dsa_n, automatic=dsa_auto, eligibility=dsa_n/len(dsa), end_to_end_auto=dsa_auto/len(dsa),
        within_eligible_auto=dsa_auto/dsa_n))
    pd.DataFrame(coverage).to_csv(HERE/"end_to_end_coverage.csv", index=False)

    old = read("studies/imu_intake_audit/export/native_scores.csv")
    checks = []
    for row in old.query("method == 'dual_tree' and seconds == 12").itertuples():
        new = working[working.dataset.eq(row.corpus+"_native") & working.policy.eq("dual_original") &
                      np.isclose(working.fraction,row.fraction)].iloc[0]
        expected = (row.automatic, row.known_auto, row.unknown_auto, row.SI_magnified+row.g_missed)
        actual = (new.actual_auto,new.known_auto,new.unknown_auto,new.known_errors)
        assert actual == expected, (row.corpus, expected, actual)
        checks.append(dict(dataset=row.corpus, fraction=row.fraction, expected=list(map(int,expected)),
                           actual=list(map(int,actual)), passed=True))
    (HERE/"reproduction_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(INPUTS))}
    for p in (HERE/"phone_person_map.csv", HERE/"watch_person_map.csv"):
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (HERE/"provenance.json").write_text(json.dumps(dict(base_commit="a0b7f45daa7b51e890f826b658fbafd2b90312f6",
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, inputs=hashes,
        phone_tree="https://api.github.com/repos/AZI350/Smartphone-IMU-Three-Positions-Dataset/git/trees/348768b8034ccd7d01d696cd62cc1d673a34a186?recursive=1",
        watch_manifest="https://raw.githubusercontent.com/ParvinGhaffarzadeh/Apple-Watches-and-Force-Plate-dataset/406a9f0552dd7ef1261d961e48a3a06b43f1fcff/trial_manifest.csv"),indent=2)+"\n")
    print(pd.DataFrame(overlap).to_string(index=False))
    print(working.query("fraction < .8").to_string(index=False))


if __name__ == "__main__":
    main()
