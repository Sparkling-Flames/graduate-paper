"""A single controlled constant-offset intervention; protocol.md was written first."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "studies/journal96"))
import evaluate
from review_controls import statistics, G
from selector import fit_reference

OFFSETS = (0., .01, .03, .1, .3, 1.)


def demean(x):
    y = np.asarray(x, dtype=float).copy()
    y[:, :3] -= y[:, :3].mean(axis=2, keepdims=True)
    return y


def source_refs():
    cols = [f"{sensor}-{axis}-{i}" for sensor in ("accel", "gyro") for axis in "xyz" for i in range(60)]
    x = pd.read_csv(ROOT / "data/journal_expansion_source/UCI/train.csv", usecols=cols)[cols].to_numpy().reshape(-1, 6, 60)
    assert len(x) == 2420
    return {"original_A": statistics(x)[:3], "window_demean_A": statistics(demean(x))[:3]}, float(np.quantile(fit_reference(x)[1], .25))


def summarize(d, keys):
    q = d.copy()
    q["si_auto"] = q.encoding.eq("SI") & q.auto
    q["g_auto"] = q.encoding.eq("g") & q.auto
    q["si_wrong"] = q.encoding.eq("SI") & q.wrong
    q["g_wrong"] = q.encoding.eq("g") & q.wrong
    q["low_wrong"] = q.low_motion & q.wrong
    out = q.groupby(keys, dropna=False).agg(total=("record", "size"), automatic=("auto", "sum"),
        si_automatic=("si_auto", "sum"), g_automatic=("g_auto", "sum"), wrong=("wrong", "sum"),
        si_wrong=("si_wrong", "sum"), g_wrong=("g_wrong", "sum"), low_motion_wrong=("low_wrong", "sum")).reset_index()
    out["review"] = out.total - out.automatic
    out["coverage"] = out.automatic / out.total
    out["auto_error"] = out.wrong / out.automatic.replace(0, np.nan)
    return out


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    cohort = pd.read_csv(PARENT / "cohort.csv")
    cohort = cohort[cohort.status.eq("eligible")].sort_values("record").copy()
    assert len(cohort) == 216 and cohort.record.is_unique
    refs, cutoff = source_refs()
    old = pd.read_csv(PARENT / "decisions.csv.gz")
    old_native = old[(old.view.eq("native_lacc")) & old.duration_s.eq(96) & old.method.eq("paired_ratio") & old.policy.eq("forced") & old.encoding.eq("SI")].set_index("record")
    rows, checks = [], []
    max_gyro_error = 0.
    max_energy_error = 0.
    max_recovered_dynamic_error = 0.
    for index, r in enumerate(cohort.itertuples(index=False)):
        with np.load(ROOT / "data/journal_expansion_raw" / (r.record + ".npz")) as f:
            v = f["values"]
        x, info, status = evaluate.opening({"t": v[:, 0], "acc": v[:, 1:4], "gyro": v[:, 4:7]})
        assert status == "eligible" and x.shape == (32, 6, 60)
        native_delta = float(statistics(x)[0] - old_native.loc[r.record, "stat"])
        assert abs(native_delta) < 1e-10
        dynamic = demean(x)
        base_energy = np.mean(dynamic[:, :3] ** 2, axis=(1, 2))
        gyro = float(np.median(fit_reference(x)[1]))
        metadata = {"record": r.record, "person": r.person, "device": r.device, "activity": r.activity,
                    "gyro_log_rms": gyro, "low_motion": gyro <= cutoff}
        for offset in OFFSETS:
            z = dynamic.copy()
            z[:, 0] += offset
            gyro_error = float(np.max(np.abs(z[:, 3:] - x[:, 3:])))
            energy_error = float(np.max(np.abs(np.mean(z[:, :3]**2, axis=(1, 2)) - base_energy - offset**2/3)))
            recovered_error = float(np.max(np.abs(demean(z)[:, :3] - dynamic[:, :3])))
            assert gyro_error == 0. and energy_error < 1e-10 and recovered_error < 1e-10
            max_gyro_error = max(max_gyro_error, gyro_error)
            max_energy_error = max(max_energy_error, energy_error)
            max_recovered_dynamic_error = max(max_recovered_dynamic_error, recovered_error)
            checks.append({**metadata, **info, "offset_m_s2": offset, "native_stat_delta": native_delta,
                           "gyro_max_abs_delta": gyro_error, "energy_identity_max_abs_delta": energy_error,
                           "recovered_dynamic_max_abs_delta": recovered_error,
                           "dynamic_acc_rms": float(np.sqrt(np.mean(base_energy))),
                           "intervened_acc_rms": float(np.sqrt(np.mean(z[:, :3]**2)))})
            for encoding, multiplier, correct in (("SI", 1., "keep"), ("g", 1/G, "convert")):
                encoded = z.copy()
                encoded[:, :3] *= multiplier
                for estimator in ("original_A", "window_demean_A"):
                    received = encoded if estimator == "original_A" else demean(encoded)
                    for decision in evaluate.decisions(received, refs[estimator], encoding, correct):
                        if decision["method"] == "paired_ratio":
                            rows.append({**metadata, "offset_m_s2": offset, "estimator": estimator, **decision})
        if (index + 1) % 72 == 0:
            print(f"processed {index + 1}/216 recordings", flush=True)
    d = pd.DataFrame(rows)
    assert len(d) == 216 * 6 * 2 * 2 * 2
    d.to_csv(out / "decisions.csv.gz", index=False)
    pd.DataFrame(checks).to_csv(out / "intervention_checks.csv", index=False)
    q = d[d.policy.eq("forced")].copy()
    ticket_keys = sorted(set(zip(q.record, q.encoding)))
    tickets = dict(zip(ticket_keys, np.random.default_rng(917).permutation(len(ticket_keys))))
    q["tie"] = [tickets[k] for k in zip(q.record, q.encoding)]
    rankings = []
    for _, group in q.groupby(["estimator", "offset_m_s2"]):
        assert len(group) == 432
        group = group.sort_values(["agree_subgroups", "distance", "tie"], ascending=[False, True, True]).copy()
        group["rank"] = np.arange(1, 433)
        group["queue_auto"] = group["rank"] <= 330
        rankings.append(group)
    q = pd.concat(rankings, ignore_index=True)
    q.to_csv(out / "ranked_submissions.csv.gz", index=False)
    queue = q.copy()
    queue["policy"] = "budget330"
    queue["auto"] = queue.queue_auto
    queue["right"] &= queue.auto
    queue["wrong"] &= queue.auto
    scored = pd.concat([d, queue], ignore_index=True)
    summary = summarize(scored, ["estimator", "offset_m_s2", "policy"])
    summary.to_csv(out / "summary.csv", index=False)
    summarize(scored, ["estimator", "offset_m_s2", "policy", "encoding"]).to_csv(out / "summary_by_encoding.csv", index=False)

    # One row per recording/offset/encoding/policy, with both methods side by side.
    pair_keys = ["record", "person", "device", "activity", "offset_m_s2", "encoding", "policy", "gyro_log_rms", "low_motion"]
    fields = ["choice", "auto", "right", "wrong", "stat", "source_ref", "distance", "agree_subgroups"]
    paired = d[d.estimator.eq("original_A")][pair_keys + fields].merge(
        d[d.estimator.eq("window_demean_A")][pair_keys + fields], on=pair_keys,
        validate="one_to_one", suffixes=("_original_A", "_window_demean_A"))
    for estimator in ("original_A", "window_demean_A"):
        ranks = q[q.estimator.eq(estimator)][["record", "offset_m_s2", "encoding", "rank", "queue_auto"]].rename(
            columns={"rank": f"rank_{estimator}", "queue_auto": f"queue_auto_{estimator}"})
        paired = paired.merge(ranks, on=["record", "offset_m_s2", "encoding"], validate="many_to_one")
    paired.to_csv(out / "paired_record_results.csv", index=False)

    invariance = q[q.estimator.eq("window_demean_A")].merge(
        q[q.estimator.eq("window_demean_A") & q.offset_m_s2.eq(0)][["record", "encoding", "choice", "stat", "distance", "agree_subgroups", "queue_auto"]],
        on=["record", "encoding"], validate="many_to_one", suffixes=("", "_zero"))
    max_stat_delta = float((invariance.stat - invariance.stat_zero).abs().max())
    max_distance_delta = float((invariance.distance - invariance.distance_zero).abs().max())
    assert max_stat_delta < 1e-10 and max_distance_delta < 1e-10
    for key in ("choice", "agree_subgroups", "queue_auto"):
        assert invariance[key].eq(invariance[f"{key}_zero"]).all(), key
    all_policy_invariance = d[d.estimator.eq("window_demean_A")].merge(
        d[d.estimator.eq("window_demean_A") & d.offset_m_s2.eq(0)][["record", "encoding", "policy", "choice", "auto"]],
        on=["record", "encoding", "policy"], validate="many_to_one", suffixes=("", "_zero"))
    assert all_policy_invariance.choice.eq(all_policy_invariance.choice_zero).all()
    assert all_policy_invariance.auto.eq(all_policy_invariance.auto_zero).all()
    stat_grid = q[q.estimator.eq("original_A")].pivot(index=["record", "encoding"], columns="offset_m_s2", values="stat")
    assert (np.diff(stat_grid.to_numpy(), axis=1) >= -1e-10).all()
    old_zero = old[old.view.eq("window_demean") & old.duration_s.eq(96) & old.method.eq("paired_ratio")]
    check_zero = d[d.estimator.eq("window_demean_A") & d.offset_m_s2.eq(0)].merge(
        old_zero[["record", "encoding", "policy", "choice", "stat"]], on=["record", "encoding", "policy"],
        validate="one_to_one", suffixes=("", "_old"))
    assert len(check_zero) == 864 and check_zero.choice.eq(check_zero.choice_old).all()
    assert (check_zero.stat-check_zero.stat_old).abs().max() < 1e-10
    audit = {"recordings": len(cohort), "people": int(cohort.person.nunique()), "devices": int(cohort.device.nunique()),
             "submissions_per_condition": 432, "matched_budget_automatic": 330, "offsets_m_s2": OFFSETS,
             "source_refs": {k: v.tolist() for k, v in refs.items()}, "gyro_cutoff_log": cutoff,
             "max_gyro_abs_delta": max_gyro_error, "max_energy_identity_abs_delta": max_energy_error,
             "max_recovered_dynamic_abs_delta": max_recovered_dynamic_error,
             "demean_max_stat_delta_from_zero": max_stat_delta, "demean_max_distance_delta_from_zero": max_distance_delta,
             "demean_forced_choices_and_budget_membership_invariant": True,
             "demean_selective_choices_and_membership_invariant": True,
             "original_A_stat_nondecreasing_for_every_record_and_encoding": True,
             "all_native_original_A_statistics_reproduced": True,
             "all_zero_offset_demean_decisions_reproduced": True}
    (out / "validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
