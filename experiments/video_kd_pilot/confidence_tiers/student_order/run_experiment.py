"""Assign a teacher's within-tier targets by group-cross-fitted hard-label student ranks."""
import os
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

HERE = Path(__file__).resolve().parent
TIERS = HERE.parent
sys.path.insert(0, str(TIERS))
from score import DATA, OUT, SEEDS, network, predict, refresh_bn
from train_tiers import EPOCH, PRETRAINED, fit
from run_cnn import CONFIG
from train import write_json


RANKER_SEED = 20261210
ENDPOINT = f"epoch_{EPOCH}.pt"


def record_assignment(path, frame):
    if path.is_file():
        pd.testing.assert_frame_equal(pd.read_csv(path), frame.reset_index(drop=True),
                                      check_dtype=False, rtol=1e-12, atol=1e-12)
    else:
        frame.to_csv(path, index=False)


def nested_ce_scores(dev, frames, labels):
    scores, runs = [], []
    for first, second in combinations(range(4), 2):
        train = ~dev.fold.isin([first, second])
        fit_ids = np.flatnonzero(train)
        x, y = frames[fit_ids], labels[fit_ids]
        assert set(dev.loc[train, "group"]).isdisjoint(dev.loc[~train, "group"])
        folder = HERE / "rankers" / f"omit_{first}_{second}"
        # No evaluation clip enters even the monitor used by the common trainer.
        fit(folder, "ce", RANKER_SEED, x, y, x, y, epochs=EPOCH, save_epochs=(EPOCH,))
        model = refresh_bn(network(folder, ENDPOINT), x)
        weights = (folder / ENDPOINT).relative_to(HERE).as_posix()
        runs.append(dict(held_a=first, held_b=second, seed=RANKER_SEED, train_clips=len(y),
                         train_groups=dev.loc[train, "group"].nunique(), checkpoint=weights))
        for outer, inner in ((first, second), (second, first)):
            subset = dev.loc[dev.fold.eq(inner), ["clip", "label", "group"]].copy()
            held_x = frames[subset.index.to_numpy()]
            raw, flip = [predict(model, view).double().numpy() for view in (held_x, held_x.flip([3]))]
            subset["ce_raw"] = raw[:, 1] - raw[:, 0]
            subset["ce_flip"] = flip[:, 1] - flip[:, 0]
            signed = (2 * subset.label.to_numpy() - 1)[:, None] * subset[["ce_raw", "ce_flip"]].to_numpy()
            subset["ce_true_p"] = expit(signed / 2).mean(axis=1)
            subset["ce_percentile"] = subset.groupby("label").ce_true_p.rank(method="average", pct=True)
            scores.append(subset.assign(outer=outer, inner=inner, ranker=weights))
    pd.DataFrame(runs).to_csv(HERE / "ranker_runs.csv", index=False)
    result = pd.concat(scores, ignore_index=True)
    assert len(result) == 3 * len(dev) and not result.duplicated(["outer", "clip"]).any()
    return result


def assign_targets(outer, train, ranks):
    mapping = pd.read_csv(TIERS / "mappings" / f"fold{outer}.csv").set_index("clip").loc[train["clip"]]
    columns = ["label", "group", "clip_fold", "tier", "raw", "flip", "true_p_T2"]
    plan = mapping[columns].reset_index().merge(ranks[ranks.outer.eq(outer)], on=["clip", "label", "group"],
                                                 sort=False, validate="one_to_one")
    np.testing.assert_array_equal(plan[["clip", "label", "group", "inner"]], train[["clip", "label", "group", "fold"]])
    assert plan.clip_fold.eq(plan.inner).all() and plan.outer.ne(plan.inner).all()
    donor = np.full(len(plan), -1)
    for _, cell in plan.groupby(["label", "tier"]):
        recipients = cell.sort_values(["ce_percentile", "clip"]).index.to_numpy()
        teachers = cell.sort_values(["true_p_T2", "clip"]).index.to_numpy(copy=True)
        assert len(recipients) > 1
        plan.loc[recipients, "self_before_swap"] = (recipients == teachers).astype(int)
        for i in np.flatnonzero(recipients == teachers):
            if teachers[i] == recipients[i]:
                adjacent = i + 1 if i + 1 < len(teachers) else i - 1
                teachers[i], teachers[adjacent] = teachers[adjacent], teachers[i]
        donor[recipients] = teachers
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(plan)))
    np.testing.assert_array_equal(plan[["label", "tier"]], plan.iloc[donor][["label", "tier"]])
    assert (donor != np.arange(len(plan))).all()
    plan["donor_clip"] = plan["clip"].to_numpy()[donor]
    plan["assigned_true_p_T2"] = plan.true_p_T2.to_numpy()[donor]
    plan["self_before_swap"] = plan.self_before_swap.astype(int)
    return plan, donor


def replay_anchor(args, teacher):
    seed = SEEDS[0]
    reference = PRETRAINED / "fits" / "0" / f"kd_{seed}"
    with TemporaryDirectory(prefix="rlvs_student_order_") as name:
        folder = Path(name)
        fit(folder, "kd", seed, *args, teacher, epochs=EPOCH, save_epochs=(EPOCH,))
        state = torch.load(folder / ENDPOINT, map_location="cpu", weights_only=True)
        saved = torch.load(reference / ENDPOINT, map_location="cpu", weights_only=True)
        assert state.keys() == saved.keys() and all(torch.equal(t, saved[key]) for key, t in state.items())
        pd.testing.assert_frame_equal(pd.read_csv(folder / "curves.csv"),
                                      pd.read_csv(reference / "curves.csv").iloc[:EPOCH], check_exact=True)
    write_json(HERE / "anchor.json", dict(fold=0, seed=seed, epoch=EPOCH, identical_tensors=len(state),
                                          identical_curve_rows=EPOCH,
                                          reference=(reference / ENDPOINT).relative_to(TIERS.parent).as_posix()))


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == 0.5
    manifest = pd.read_csv(OUT / "manifest.csv")
    dev = manifest.query("dataset == 'rlvs_full' and fold >= 0")[["clip", "group", "label", "fold", "index"]]
    dev = dev.reset_index(drop=True)
    assert (len(dev), dev.group.nunique()) == (924, 80) and dev["clip"].is_unique
    assert dev.groupby("group").fold.nunique().eq(1).all()
    record_assignment(HERE / "development_clips.csv", dev)
    cache = np.load(DATA / "rlvs_full_rgb.npy", mmap_mode="r")
    frames = torch.from_numpy(cache[dev["index"].to_numpy()]).cuda()
    labels = torch.tensor(dev.label.to_numpy(), dtype=torch.long)
    ranks = nested_ce_scores(dev, frames, labels)
    (HERE / "mappings").mkdir(exist_ok=True)
    predictions, runs = [], []
    for outer in range(4):
        train, val = dev[dev.fold.ne(outer)], dev[dev.fold.eq(outer)]
        ix, vx = train.index.to_numpy(), val.index.to_numpy()
        args = (frames[ix], labels[ix], frames[vx], labels[vx])
        plan, donor = assign_targets(outer, train, ranks)
        record_assignment(HERE / "mappings" / f"fold{outer}.csv", plan)
        margin = torch.tensor(plan[["raw", "flip"]].to_numpy(), dtype=torch.float32, device="cuda")
        teacher = torch.stack([-margin / 2, margin / 2], dim=-1)
        if outer == 0:
            replay_anchor(args, teacher)
        targets = teacher[donor]
        for seed in SEEDS:
            folder = HERE / "fits" / str(outer) / f"rank_{seed}"
            fit(folder, "kd", seed, *args, targets, epochs=EPOCH, save_epochs=(EPOCH,))
            model = refresh_bn(network(folder, ENDPOINT), args[0])
            assert sum(p.numel() for p in model.parameters()) == 19258
            logits = predict(model, args[2]).double()
            predictions.append(val[["clip", "label", "group", "fold"]].assign(
                seed=seed, method="rank", p=logits.softmax(1)[:, 1].numpy(),
                margin=(logits[:, 1] - logits[:, 0]).numpy()))
            runs.append(dict(fold=outer, seed=seed, epoch=EPOCH, train_clips=len(train), val_clips=len(val),
                             checkpoint=(folder / ENDPOINT).relative_to(HERE).as_posix()))
    result = pd.concat(predictions, ignore_index=True)
    assert len(result) == 924 * len(SEEDS) and not result.duplicated(["clip", "seed"]).any()
    result.to_csv(HERE / "predictions.csv.gz", index=False)
    pd.DataFrame(runs).to_csv(HERE / "student_runs.csv", index=False)


if __name__ == "__main__":
    main()
