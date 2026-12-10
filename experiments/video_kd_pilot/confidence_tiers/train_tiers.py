"""Train fold-specific students with teacher scores permuted within confidence halves."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
PRETRAINED = PILOT / "pretrained_teacher"
sys.path.insert(0, str(PILOT / "epoch_threshold_review"))
from extend import MAPS, SEEDS, fit, get_data
from run_cnn import CONFIG

EPOCH = 30


def assign_donors(margins):
    members = margins.copy()
    labels = members.label.to_numpy()
    views = members[["raw", "flip"]].to_numpy()
    members["true_p_T2"] = expit((2 * labels - 1)[:, None] * views / 2).mean(axis=1)
    bands = np.zeros(len(members), dtype=np.int64)
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        order = np.argsort(members.true_p_T2.to_numpy()[indices], kind="stable")
        bands[indices[order[len(indices) // 2:]]] = 1
    members["tier"] = bands
    for key in MAPS:
        rng = np.random.default_rng(key)
        donor = np.arange(len(members))
        for label in (0, 1):
            for band in (0, 1):
                indices = np.flatnonzero((labels == label) & (bands == band))
                assert len(indices) >= 2
                cycle = rng.permutation(indices)
                donor[cycle] = np.roll(cycle, 1)
        assert np.array_equal(np.sort(donor), np.arange(len(members)))
        assert (donor != np.arange(len(members))).all()
        assert np.array_equal(labels[donor], labels) and np.array_equal(bands[donor], bands)
        members[str(key)] = members.index.to_numpy()[donor]
    return members


def check_anchor(args, hints):
    seed = SEEDS[0]
    previous = PRETRAINED / "fits" / "0" / f"kd_{seed}"
    archive = HERE / "anchor" / f"kd_{seed}"
    with TemporaryDirectory(prefix="rlvs_kd_anchor_") as scratch:
        # Always train the anchor in the current backend, even when a saved copy ships with the run.
        path = Path(scratch) / archive.name if (archive / "done.json").exists() else archive
        fit(path, "kd", seed, *args, hints, epochs=EPOCH, save_epochs=(EPOCH,))
        state = torch.load(path / "epoch_30.pt", weights_only=True, map_location="cpu")
        curve = pd.read_csv(path / "curves.csv")
    reference = torch.load(previous / "epoch_30.pt", weights_only=True, map_location="cpu")
    assert state.keys() == reference.keys()
    different = [k for k, v in state.items() if not torch.equal(v, reference[k])]
    history = pd.read_csv(previous / "curves.csv").iloc[:EPOCH]
    report = dict(fold=0, seed=seed, epoch=EPOCH, clip_count=len(args[1]),
                  reference="pretrained_teacher/fits/0/" + previous.name + "/epoch_30.pt",
                  state_tensors=len(state), differing_tensors=different,
                  max_abs_tensor_difference=max((v.double() - reference[k].double()).abs().max().item()
                                                for k, v in state.items()),
                  all_30_curves_equal=curve.equals(history))
    (HERE / "anchor_replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Anchor replay", report, flush=True)
    if different or not report["all_30_curves_equal"]:
        raise RuntimeError("The archived endpoints do not replay; refit paired baselines before comparing arms.")


def record_completed_runs():
    rows = []
    for fold in range(4):
        for key in MAPS:
            for seed in SEEDS:
                folder = HERE / "fits" / str(fold) / f"tier{key}_{seed}"
                meta = json.loads((folder / "done.json").read_text(encoding="utf-8"))
                assert meta["parameters"] == 19258 and meta["epochs"] == EPOCH
                curve = pd.read_csv(folder / "curves.csv")
                assert curve.epoch.tolist() == list(range(1, EPOCH + 1))
                checkpoint = folder / f"epoch_{EPOCH}.pt"
                assert checkpoint.is_file() and meta["seed"] == seed
                rows.append(dict(fold=fold, donor_map=key, seed=seed, epoch=EPOCH,
                                 train_clips=meta["train_clips"], val_clips=meta["val_clips"],
                                 seconds=meta["seconds"], weights=checkpoint.relative_to(HERE).as_posix()))
    pd.DataFrame(rows).to_csv(HERE / "training_runs.csv", index=False)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == .5
    teachers = pd.read_csv(PRETRAINED / "teacher_logits.csv.gz")
    (HERE / "mappings").mkdir(exist_ok=True)
    for fold in range(4):
        rows, args = get_data("rlvs_full", fold)
        clips = pd.Index(rows["clip"])
        margins = teachers[teachers.fold.eq(fold)].set_index("clip").loc[clips]
        assert np.array_equal(rows.fold, margins.clip_fold) and (margins.clip_fold != fold).all()
        assert np.array_equal(rows.label, margins.label) and np.array_equal(rows.group, margins.group)
        plan = assign_donors(margins[["label", "group", "clip_fold", "raw", "flip"]])
        receipt = HERE / "mappings" / f"fold{fold}.csv"
        if receipt.exists():
            pd.testing.assert_frame_equal(pd.read_csv(receipt).set_index("clip"), plan)
        else:
            plan.to_csv(receipt)
        margin = torch.tensor(plan[["raw", "flip"]].to_numpy(), dtype=torch.float32, device="cuda")
        hints = torch.stack([-margin / 2, margin / 2], dim=-1)
        if fold == 0:
            check_anchor(args, hints)
        for key in MAPS:
            donor = clips.get_indexer(plan[str(key)])
            assert (donor >= 0).all()
            soft = hints[donor]
            for seed in SEEDS:
                path = HERE / "fits" / str(fold) / f"tier{key}_{seed}"
                fit(path, "kd", seed, *args, soft, epochs=EPOCH, save_epochs=(EPOCH,))
    record_completed_runs()


if __name__ == "__main__":
    main()
