"""One separately labelled same-host check of whether intermediate evaluation changes training.

The fixed matrix is never edited. This invokes the unchanged canonical trainer for
fold 0 / C1 / seed 20261121 with evaluations at 5,10,15,20,30 instead of only 30.
The primary matrix's endpoint remains fixed at epoch 30; this probe is an audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run", action="store_true", help="Execute the single additional training run")
    args = parser.parse_args()
    repo, pixels, baseline, output = [p.resolve() for p in
                                     (args.repo, args.pixels, args.baseline_run, args.output)]
    config = read(baseline/"config.json")
    assert config["seed"] == 20261121 and config["provenance"]["fold"] == 0
    assert config["config"]["epochs"] == 30 and config["config"]["selection_epochs"] == [30]
    assert config["config"]["logit_weight"] == config["config"]["ce_weight"] == .5
    assert config["threads"] == args.threads == 4 and config["device"] == "cpu"
    output.mkdir(parents=True, exist_ok=True)
    run = output/"fold0_C1_seed20261121_evaluate_5_10_15_20_30"
    trainer = repo/"experiments/video_kd_pilot/cloud_followup_20261206/training_extension/fixed_student_kd.py"
    teacher = repo/"experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz"
    command = [sys.executable, str(trainer), "--repo", str(repo), "--pixels", str(pixels),
               "--output", str(run), "--fold", "0", "--seed", "20261121", "--device", "cpu",
               "--threads", str(args.threads), "--epochs", "30", "--selection-epochs", "5", "10", "15", "20", "30",
               "--temperature", "2", "--lambda-kd", ".5", "--teacher-logits", str(teacher)]
    plan = dict(purpose="Single same-host evaluation-cadence audit; excluded from the 48-model primary matrix",
                baseline_run=str(baseline), probe_run=str(run), command=command,
                changed_fit_fields=["selection_epochs"], original_selection_epochs=[30],
                probe_selection_epochs=[5,10,15,20,30], trainer_sha256=digest(trainer),
                source_unmodified=True, baseline_config_sha256=digest(baseline/"config.json"),
                teacher_sha256=digest(teacher), script_sha256=digest(Path(__file__)))
    (output/"planned_probe.json").write_text(json.dumps(plan, indent=2)+"\n")
    if args.run:
        print(json.dumps({"starting_probe":str(run),"threads":args.threads}), flush=True)
        with (output/"training.log").open("a") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise SystemExit(f"Probe trainer failed with {process.returncode}; see {output/'training.log'}")
    if not (run/"done.json").is_file():
        print(json.dumps({"prepared":True,"executed":False,"plan":str(output/"planned_probe.json")}), flush=True)
        return

    new_config = read(run/"config.json")
    changed = {key:[config["config"][key],new_config["config"][key]]
               for key in config["config"] if config["config"][key]!=new_config["config"][key]}
    assert changed == {"selection_epochs":[[30],[5,10,15,20,30]]}
    for key in ["inputs_sha256", "seed", "device", "threads", "torch_version",
                "extension_sha256", "canonical_train_sha256"]:
        assert config[key] == new_config[key]
    first, second = read(baseline/"done.json"), read(run/"done.json")
    assert first["initial_state_sha256"] == second["initial_state_sha256"]
    assert first["batch_stream_sha256"] == second["batch_stream_sha256"]

    torch.set_num_threads(2)
    a = torch.load(baseline/"epoch_30.pt", map_location="cpu", weights_only=True)
    b = torch.load(run/"epoch_30.pt", map_location="cpu", weights_only=True)
    assert set(a) == set(b)
    state_rows = []
    for key in a:
        assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype
        delta = b[key].double()-a[key].double()
        state_rows.append(dict(key=key, identical=bool(torch.equal(a[key],b[key])),
                               changed_elements=int(torch.count_nonzero(a[key]!=b[key])),
                               max_absolute_difference=float(delta.abs().max())))
    states = pd.DataFrame(state_rows)
    states.to_csv(output/"raw30_state_comparison.csv", index=False)

    curves = []
    a_curve, b_curve = pd.read_csv(baseline/"curves.csv"),pd.read_csv(run/"curves.csv")
    assert list(a_curve.epoch) == list(b_curve.epoch) == list(range(1,31))
    for field in ["loss","ce","logit_kd_t2","feature_kd"]:
        x,y = a_curve[field].to_numpy(),b_curve[field].to_numpy()
        curves.append(pd.DataFrame(dict(epoch=np.arange(1,31),metric=field,
            endpoint_only=x,intermediate_evaluation=y,difference=y-x)))
    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(output/"training_curve_comparison.csv",index=False)

    a_p = pd.read_csv(baseline/"validation_predictions.csv.gz").set_index("clip",verify_integrity=True)
    b_p = pd.read_csv(run/"validation_predictions.csv.gz")
    b_p = b_p.loc[b_p.epoch.eq(30)].set_index("clip",verify_integrity=True).loc[a_p.index]
    np.testing.assert_array_equal(a_p.label,b_p.label)
    np.testing.assert_array_equal(a_p.group,b_p.group)
    dp = b_p.p.to_numpy()-a_p.p.to_numpy()
    decision_difference = (a_p.p>.5).to_numpy() != (b_p.p>.5).to_numpy()
    per_clip = a_p[["index","label","group"]].copy().assign(
        endpoint_only_probability=a_p.p.to_numpy(), intermediate_evaluation_probability=b_p.p.to_numpy(),
        probability_difference=dp, argmax_difference=decision_difference)
    per_clip.to_csv(output/"epoch30_prediction_comparison.csv",index=True)
    summary = dict(single_probe=True, excluded_from_primary_matrix=True,
                   changed_fit_fields=changed, initialization_input_and_batch_stream_hashes_match=True,
                   identical_raw30_state=bool(states.identical.all()),
                   raw_state_changed_elements=int(states.changed_elements.sum()),
                   raw_state_max_absolute_difference=float(states.max_absolute_difference.max()),
                   identical_all_epoch_training_losses=bool(curve.difference.eq(0).all()),
                   max_absolute_training_loss_difference=float(curve.difference.abs().max()),
                   epoch30_validation_clips=len(a_p),
                   identical_epoch30_probabilities=bool(np.array_equal(a_p.p,b_p.p)),
                   max_absolute_epoch30_probability_difference=float(np.abs(dp).max()),
                   argmax_differences=int(decision_difference.sum()),
                   interpretation="An observed same-host test of evaluation cadence; not proof of cross-host reproducibility",
                   actual_probe_selected_epoch=second["selected_epoch"],
                   selected_probe_checkpoint_not_used=True,
                   trainer_sha256=digest(trainer),baseline_raw30_sha256=digest(baseline/"epoch_30.pt"),
                   probe_raw30_sha256=digest(run/"epoch_30.pt"),script_sha256=digest(Path(__file__)))
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
