"""Source-bundle unit sharing, using archived recording statistics only.

Run from any directory: python -B studies/journal_expansion_20261201/source_groups/run.py
No historical files are modified; simulation truth is not an argument to predict().
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parents[1] / "journal96"
G = 9.80665
LOG_G = np.log(G)
METHODS = ["record_A", "record_B", "bundle_median", "bundle_topgyro3", "low_motion_borrow"]
EXTRA_METHODS = ["guarded_low_borrow", "low_motion_defer"]
SCENARIOS = ["shared", "one_exception", "independent_half"]
EXTRA_SCENARIOS = ["exception_10pct", "exception_25pct", "exception_50pct"]
DATASETS = {"HAR_PMD": "har_pmd/results", "RIDI": "ridi_results",
            "OxIOD_strict": "oxiod_results", "OxIOD_clock_sensitivity": "oxiod_clock_sensitivity"}


def rounded(numerator, denominator):
    return (2 * numerator + denominator) // (2 * denominator)


def load_dataset(name, relative):
    d = pd.read_csv(JOURNAL / relative / "decisions.csv")
    inv = pd.read_csv(JOURNAL / relative / "recordings.csv")
    d = d[d.policy.eq("forced")].copy()
    ids = np.array(sorted(inv.loc[inv.status.eq("eligible"), "record"]))
    meta = d[d.method.eq("paired_ratio") & d.encoding.eq("SI")].set_index("record").loc[ids].reset_index()
    if name == "HAR_PMD":
        extra = pd.read_csv(JOURNAL / "har_pmd/members.csv")[["record", "activity", "environment"]]
        meta = meta.merge(extra, on="record", validate="one_to_one")
        meta["bundle"] = "person_phone:" + meta.person.astype(str) + ":" + meta.device.astype(str)
        meta["group_basis"] = "participant_same_phone_collection"
    elif name == "RIDI":
        meta["bundle"] = "record_prefix:" + meta.person.astype(str)
        meta["group_basis"] = "filename_prefix_not_verified_person_or_device"
        meta["activity"] = meta.record.str.split("_").str[1].fillna("unknown")
        meta["environment"] = "unknown"
    else:
        bundle, basis = [], []
        for row in meta.itertuples():
            if pd.notna(row.person):
                bundle.append(f"declared:{row.person}:{row.device}")
                basis.append("declared_person_and_device")
            else:
                bundle.append("directory:" + "/".join(row.record.split("/")[:2]))
                basis.append("published_directory_unknown_person")
        meta["bundle"], meta["group_basis"] = bundle, basis
        meta["activity"] = meta.record.str.split("/").str[0]
        meta["environment"] = "unknown"
    meta["dataset"] = name
    group_names = np.array(sorted(meta.bundle.unique()))
    group_ids = np.searchsorted(group_names, meta.bundle.to_numpy())
    blocks = [np.flatnonzero(group_ids == j) for j in range(len(group_names))]
    arrays = {}
    for label, code in [("A", "paired_ratio"), ("B", "separate_medians")]:
        q = d[d.method.eq(code)]
        arrays[label] = {}
        for field in ["stat", "source_ref", "distance", "agree_subgroups", "choice", "wrong"]:
            arrays[label][field] = q.pivot(index="record", columns="encoding", values=field).loc[ids, ["SI", "g"]].to_numpy()
        assert np.allclose(arrays[label]["stat"][:, 0] - arrays[label]["stat"][:, 1], LOG_G)
        assert np.allclose(arrays[label]["source_ref"], arrays[label]["source_ref"][0, 0])
    assert meta.record.is_unique and np.array_equal(meta.record, ids)
    return meta, arrays, group_ids, blocks, group_names


def observe(arrays, encoding):
    """Expose only the received representation, with no ground-truth unit flag."""
    rows = np.arange(len(encoding))
    out = {}
    for label in ["A", "B"]:
        x = arrays[label]
        out[label] = {field: x[field][rows, encoding] for field in ["stat", "source_ref", "distance", "agree_subgroups"]}
        out[label]["convert"] = x["choice"][rows, encoding] == "convert"
    return out


def predict(observed, gyro, low, blocks, followup=False):
    """Predict with source statistics, visible grouping, and known-unit gyro only."""
    n = len(gyro)
    out = {}
    for label in ["A", "B"]:
        x = observed[label]
        out[f"record_{label}"] = dict(convert=x["convert"].copy(), agreement=x["agree_subgroups"].astype(float)/4,
                                      distance=x["distance"].astype(float).copy(), borrowed=np.zeros(n, bool))
    residual = observed["A"]["stat"] - observed["A"]["source_ref"]
    summary = {key: dict(convert=np.zeros(n, bool), agreement=np.zeros(n), distance=np.zeros(n), borrowed=np.ones(n, bool))
               for key in ["bundle_median", "bundle_topgyro3"]}
    anchor_available = np.zeros(n, bool)
    for block in blocks:
        # Stable index order is recording-name order, and is unrelated to unit truth.
        anchors = block[np.argsort(-gyro[block], kind="stable")[:3]]
        anchor_available[block] = (~low[anchors]).any()
        for method, selected in [("bundle_median", block), ("bundle_topgyro3", anchors)]:
            z = np.median(residual[selected])
            convert = abs(z + LOG_G) < abs(z)
            summary[method]["convert"][block] = convert
            summary[method]["agreement"][block] = np.mean(observed["A"]["convert"][selected] == convert)
            summary[method]["distance"][block] = min(abs(z), abs(z + LOG_G))
    out.update(summary)
    out["low_motion_borrow"] = {key: val.copy() for key, val in out["record_A"].items()}
    eligible = low & anchor_available
    for key in ["convert", "agreement", "distance"]:
        out["low_motion_borrow"][key][eligible] = summary["bundle_topgyro3"][key][eligible]
    out["low_motion_borrow"]["borrowed"] = eligible
    if followup:
        out["guarded_low_borrow"] = {key: val.copy() for key, val in out["record_A"].items()}
        guarded = out["guarded_low_borrow"]
        for block in blocks:
            trusted = block[(~low[block]) & (observed["A"]["agree_subgroups"][block] == 4)
                            & (observed["A"]["distance"][block] <= np.log(2))]
            if len(trusted) < 2 or np.unique(observed["A"]["convert"][trusted]).size != 1:
                continue
            use = block[low[block]]
            convert = observed["A"]["convert"][trusted[0]]
            same = observed["A"]["convert"][use] == convert
            guarded["convert"][use] = convert
            own_agreement = observed["A"]["agree_subgroups"][use].astype(float) / 4
            guarded["agreement"][use] = np.where(same, own_agreement, 1-own_agreement)
            guarded["distance"][use] = np.abs(residual[use] + float(convert)*LOG_G)
            guarded["borrowed"][use] = True
        out["low_motion_defer"] = {key: val.copy() for key, val in out["record_A"].items()}
        out["low_motion_defer"]["agreement"][low] -= 2
    return out


def selections(predictions, file_tickets, group_tickets, group_ids, blocks):
    n, m = len(group_ids), len(blocks)
    k = rounded(n * 13, 17)
    h = rounded(m * 4, 17)
    out = {}
    for method, pred in predictions.items():
        order = np.lexsort((file_tickets, pred["distance"], -pred["agreement"]))
        chosen = np.zeros(n, bool)
        chosen[order[:k]] = True
        least_agreement = np.array([pred["agreement"][b].min() for b in blocks])
        largest_distance = np.array([pred["distance"][b].max() for b in blocks])
        worst_groups = np.lexsort((group_tickets, -largest_distance, least_agreement))[:h]
        out[method] = {"file_budget": chosen, "group_budget": ~np.isin(group_ids, worst_groups),
                       "forced": np.ones(n, bool)}
    return out


def measure(meta, encoding, wrong, selected, baseline_wrong, baseline_selected, group_ids, blocks, pred):
    low = meta.low_motion.to_numpy(bool)
    still = meta.activity.eq("still").to_numpy()
    auto_wrong = wrong & selected
    base_auto_wrong = baseline_wrong & baseline_selected
    si, g = encoding == 0, encoding == 1
    touched = np.array([(~selected[b]).any() for b in blocks])
    all_referred = np.array([(~selected[b]).all() for b in blocks])
    delta_group = np.array([base_auto_wrong[b].sum()-auto_wrong[b].sum() for b in blocks])
    good = (~wrong) & selected
    base_good = (~baseline_wrong) & baseline_selected
    return dict(records=len(meta), bundles=len(blocks), si_present=int(si.sum()), g_present=int(g.sum()),
                automatic=int(selected.sum()), review_files=int((~selected).sum()), review_bundles=int(touched.sum()),
                fully_reviewed_bundles=int(all_referred.sum()), si_auto=int((selected&si).sum()),g_auto=int((selected&g).sum()),
                si_wrong=int((auto_wrong&si).sum()),g_wrong=int((auto_wrong&g).sum()),wrong=int(auto_wrong.sum()),
                low_auto=int((low&selected).sum()),low_wrong=int((low&auto_wrong).sum()),
                still_auto=int((still&selected).sum()),still_wrong=int((still&auto_wrong).sum()),
                corrected_decisions_all=int((baseline_wrong&~wrong).sum()),damaged_decisions_all=int((~baseline_wrong&wrong).sum()),
                corrected_and_automatic=int((baseline_wrong&good).sum()),damaged_and_automatic=int((~baseline_wrong&auto_wrong).sum()),
                baseline_errors_now_reviewed=int((base_auto_wrong&~selected).sum()),
                formerly_reviewed_now_errors=int((~baseline_selected&auto_wrong).sum()),
                automatic_correct=int(good.sum()),baseline_automatic_correct=int(base_good.sum()),
                automatic_errors_saved=int(base_auto_wrong.sum()-auto_wrong.sum()),
                benefited_bundles=int((delta_group>0).sum()),tied_bundles=int((delta_group==0).sum()),harmed_bundles=int((delta_group<0).sum()),
                borrowed_files=int(pred["borrowed"].sum()),borrowed_auto=int((pred["borrowed"]&selected).sum()))


def generate_encodings(rng, scenario, groups, blocks):
    n = len(groups)
    if scenario == "independent_half":
        return rng.integers(0, 2, size=n)
    encoding = rng.integers(0, 2, size=len(blocks))[groups]
    if scenario == "one_exception" or scenario.startswith("exception_"):
        eligible = [j for j,b in enumerate(blocks) if len(b)>1]
        if scenario.startswith("exception_"):
            percent = int(scenario.removeprefix("exception_").removesuffix("pct"))
            eligible = rng.choice(eligible, rounded(len(eligible)*percent,100), replace=False)
        for j in eligible:
            row = rng.choice(blocks[j])
            encoding[row] = 1 - encoding[row]
    return encoding


def run(trials, followup=False):
    dest = HERE / "followup" if followup else HERE
    dest.mkdir(parents=True,exist_ok=True)
    scenarios = SCENARIOS + EXTRA_SCENARIOS if followup else SCENARIOS
    methods = METHODS + EXTRA_METHODS if followup else METHODS
    rows, example_rows, bundle_rows, inventory = [], [], [], []
    for name, folder in DATASETS.items():
        meta, arrays, groups, blocks, group_names = load_dataset(name, folder)
        inventory.append(meta[["dataset","record","person","device","bundle","group_basis","activity","environment","low_motion","gyro_log_rms"]])
        gyro, low = meta.gyro_log_rms.to_numpy(), meta.low_motion.to_numpy(bool)
        n, m = len(meta), len(blocks)
        for scenario in scenarios:
            for trial in range(trials):
                # Same seed is intentional across datasets/scenarios; labels never enter predictions.
                rng = np.random.default_rng(917 + trial)
                original = generate_encodings(rng, scenario, groups, blocks)
                ticket, group_ticket = rng.permutation(n), rng.permutation(m)
                for world, encoding in enumerate([original, 1-original]):
                    p = predict(observe(arrays, encoding), gyro, low, blocks, followup=followup)
                    masks = selections(p, ticket, group_ticket, groups, blocks)
                    basewrong = p["record_A"]["convert"] != encoding.astype(bool)
                    inconsistent = sum(len(np.unique(encoding[b])) > 1 for b in blocks)
                    for method, pred in p.items():
                        wrong = pred["convert"] != encoding.astype(bool)
                        for point, selected in masks[method].items():
                            result = measure(meta,encoding,wrong,selected,basewrong,masks["record_A"][point],groups,blocks,pred)
                            rows.append(dict(dataset=name, scenario=scenario, trial=trial, world=world, method=method,
                                             point=point,true_inconsistent_bundles=inconsistent,**result))
                        if trial == 0:
                            sample = meta[["dataset","record","person","device","bundle","activity","environment","low_motion","gyro_log_rms"]].copy()
                            sample["scenario"], sample["trial"], sample["world"], sample["method"] = scenario, trial, world, method
                            sample["encoding"] = np.where(encoding==0,"SI","g")
                            sample["convert"], sample["wrong"], sample["borrowed"] = pred["convert"], wrong, pred["borrowed"]
                            sample["agreement"], sample["distance"] = pred["agreement"], pred["distance"]
                            for point, mask in masks[method].items():
                                sample["selected_"+point] = mask
                            example_rows.append(sample)
                    for point in ["file_budget","group_budget","forced"]:
                        for method in methods:
                            err = (p[method]["convert"] != encoding.astype(bool)) & masks[method][point]
                            baseerr = basewrong & masks["record_A"][point]
                            for j, b in enumerate(blocks):
                                bundle_rows.append(dict(dataset=name,scenario=scenario,trial=trial,world=world,point=point,
                                                        method=method,bundle=group_names[j],records=len(b),
                                                        inconsistent=len(np.unique(encoding[b]))>1,
                                                        automatic=int(masks[method][point][b].sum()),wrong=int(err[b].sum()),
                                                        baseline_wrong=int(baseerr[b].sum()),saved=int(baseerr[b].sum()-err[b].sum())))
        print(f"{name}: {n} records, {m} visible bundles",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/"trials.csv",index=False)
    keys = ["dataset","scenario","trial","method","point"]
    paired = frame.drop(columns="world").groupby(keys,sort=False).sum(numeric_only=True).reset_index()
    paired.to_csv(dest/"paired_trials.csv",index=False)
    # Counts here are paired-world totals. They are not independent recording/person counts.
    val = [c for c in paired if c not in keys]
    summary = paired.groupby(["dataset","scenario","method","point"])[val].agg(["median","min","max"])
    summary.columns = [f"{v}_{stat}" for v,stat in summary.columns]
    summary.reset_index().to_csv(dest/"summary.csv",index=False)
    examples = pd.concat(example_rows,ignore_index=True)
    examples.to_csv(dest/"predictions_first_trial.csv.gz",index=False)
    bundles = pd.DataFrame(bundle_rows)
    bundles.to_csv(dest/"bundle_trials.csv.gz",index=False)
    pd.concat(inventory,ignore_index=True).to_csv(dest/"record_inventory.csv",index=False)
    # Per-bundle paired benefit/harm, across worlds, then repeated-assignment distribution.
    kp = ["dataset","scenario","trial","point","method","bundle"]
    bp = bundles.drop(columns=["world","inconsistent"]).groupby(kp).sum(numeric_only=True).reset_index()
    bp["benefit"],bp["harm"] = bp.saved>0,bp.saved<0
    bp.groupby(["dataset","scenario","point","method","bundle"]).agg(
        trials=("saved","size"),benefit_trials=("benefit","sum"),harm_trials=("harm","sum"),
        saved_median=("saved","median"),saved_min=("saved","min"),saved_max=("saved","max")
    ).reset_index().to_csv(dest/"who_benefits.csv",index=False)
    config=dict(trials=trials,seed_start=917,source_files=DATASETS,methods=methods,scenarios=scenarios,
                unit_candidates=[1,G],automatic_fraction="13/17",review_bundle_fraction="4/17",
                raw_signal_reprocessed=False,paired_worlds=True)
    (dest/"run_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    show=summary.reset_index().query("point=='file_budget'")
    print(show[["dataset","scenario","method","wrong_median","wrong_min","wrong_max","review_files_median","review_bundles_median"]].to_string(index=False))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--trials",type=int,default=30)
    ap.add_argument("--followup",action="store_true",help="Run prewritten post-hoc propagation protection and partial contamination scenarios")
    args=ap.parse_args()
    run(args.trials,followup=args.followup)
