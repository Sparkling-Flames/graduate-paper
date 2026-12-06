"""Run the registered 4-condition, 4-fold, 3-seed fixed-epoch CPU comparison.

Uses the archived fixed_student_kd.py without modifying its model/loss/optimizer.
No new checkpoint is selected: every run evaluates epoch 30 only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


CONDITIONS = ("CE", "C1", "scaled_C1", "C01")
SEEDS = (20261121, 20261122, 20261123)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--targets-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=2, type=int)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--seed-list", default=list(SEEDS), type=int, nargs="+")
    args = parser.parse_args()
    assert tuple(args.seed_list) == SEEDS, "This runner registers the original three paired seeds"
    assert args.jobs >= 1 and args.threads >= 1
    repo, pixels, targets_dir, output = [p.resolve() for p in (args.repo, args.pixels, args.targets_dir, args.output)]
    pilot = repo / "experiments/video_kd_pilot"
    cloud = pilot / "cloud_followup_20261206"
    script = cloud / "training_extension/fixed_student_kd.py"
    teachers = {
        "C1": pilot / "pretrained_teacher/teacher_logits.csv.gz",
        "scaled_C1": targets_dir / "scaled_C1_training_logits.csv.gz",
        "C01": cloud / "head_targets/teacher_C0p1_training_logits.csv.gz",
    }
    pixel_scope = json.loads((pixels.parent / "pixel_scope.json").read_text())
    assert pixel_scope["decoded_clips"] == 924 and not pixel_scope["holdout_decoded"]
    targets_scope = json.loads((targets_dir / "provenance.json").read_text())
    assert targets_scope["training_clip_fold_instances"] == 2772
    assert targets_scope["training_view_instances"] == 5544
    assert not targets_scope["validation_or_heldout_used_in_coefficients"]
    assert file_sha(teachers["scaled_C1"]) == targets_scope["target_sha256"]
    planned = dict(
        conditions=list(CONDITIONS), folds=list(range(4)), seeds=list(SEEDS), runs=48,
        epochs=30, selection_epochs=[30], primary_endpoint="fixed30; no checkpoint selection",
        temperature=2., lambda_by_condition={"CE": 0., "C1": .5, "scaled_C1": .5, "C01": .5},
        student_parameters=19258, student_architecture="canonical Model(8)",
        optimizer="AdamW lr=.001 weight_decay=.0001 B32; unchanged trainer",
        source_script=str(script), source_script_sha256=file_sha(script),
        teacher_source_sha256={name: file_sha(path) for name, path in teachers.items()},
        inputs=dict(repo=str(repo), pixels=str(pixels), targets_dir=str(targets_dir)),
        jobs=args.jobs, threads=args.threads, execution_python=sys.executable,
        scope="924 development clips, 80 material groups; same CPU float32 anchors; no heldout/external evaluation",
    )
    output.mkdir(parents=True, exist_ok=True)
    plan_file = output / "planned_grid.json"
    if plan_file.exists():
        assert json.loads(plan_file.read_text()) == planned, "Existing grid belongs to a different plan"
    else:
        plan_file.write_text(json.dumps(planned, indent=2)+"\n")

    def run_one(fold, seed, condition):
        name = f"fold{fold}_{condition}_seed{seed}"
        folder, log = output / name, output / (name + ".log")
        command = [sys.executable, str(script), "--repo", str(repo), "--pixels", str(pixels),
                   "--output", str(folder), "--fold", str(fold), "--seed", str(seed),
                   "--device", "cpu", "--threads", str(args.threads), "--epochs", "30",
                   "--selection-epochs", "30", "--temperature", "2", "--lambda-kd", "0" if condition == "CE" else ".5"]
        if condition != "CE":
            command += ["--teacher-logits", str(teachers[condition])]
        # Always enter the canonical trainer: it checks output identity and returns
        # completed matching runs without training. A bare done.json is not trusted.
        existed = (folder / "done.json").is_file()
        started = time.monotonic()
        with log.open("a" if existed else "w", encoding="utf-8") as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result = dict(fold=fold, seed=seed, condition=condition, folder=str(folder), log=str(log),
                      command=command, returncode=process.returncode, invoked_existing_completed_run=existed,
                      process_seconds=time.monotonic()-started)
        if process.returncode == 0:
            done = json.loads((folder / "done.json").read_text())
            assert done["epochs"] == done["selected_epoch"] == 30
            assert done["parameters"] == 19258 and done["projection_parameters"] == 0
            result.update(done)
        print(json.dumps({key: result[key] for key in
                          ["fold", "seed", "condition", "returncode", "process_seconds"]} |
                         {key: result[key] for key in ["selected_epoch", "val_f1", "val_nll"] if key in result}), flush=True)
        return result

    jobs = [(fold, seed, condition) for seed in SEEDS for fold in range(4) for condition in CONDITIONS]
    records = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for future in as_completed([executor.submit(run_one, *job) for job in jobs]):
            records.append(future.result())
            pending = output / "grid_results.json.tmp"
            pending.write_text(json.dumps(records, indent=2)+"\n")
            pending.replace(output / "grid_results.json")
    if any(row["returncode"] for row in records):
        raise SystemExit("A registered run failed; inspect its log before reporting results")


if __name__ == "__main__":
    main()
