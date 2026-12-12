"""Train students with the per-view expectation over eligible within-tier donors."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score import OUT, SEEDS, get_data, network, predict, refresh_bn
from train_tiers import CONFIG, EPOCH, fit


def targets(fold, train):
    plan = pd.read_csv(HERE.parent / "mappings" / f"fold{fold}.csv").set_index("clip").loc[train["clip"]]
    np.testing.assert_array_equal(plan[["label", "group", "clip_fold"]], train[["label", "group", "fold"]])
    temperature = CONFIG["kd_temperature"]
    prob = expit(plan[["raw", "flip"]].to_numpy() / temperature)
    mean = np.empty_like(prob)
    sizes = np.zeros(len(plan), dtype=int)
    for indices in plan.groupby(["label", "tier"]).indices.values():
        cell = prob[indices]
        sizes[indices] = len(cell) - 1
        assert len(cell) > 1
        mean[indices] = (cell.sum(axis=0) - cell) / (len(cell) - 1)
        # Enumerate the legal donors independently, including the raw/flip distinction.
        for i, row in enumerate(indices):
            np.testing.assert_allclose(mean[row], cell[np.arange(len(cell)) != i].mean(axis=0), atol=1e-14, rtol=0)
    assert np.all((mean > 0) & (mean < 1))
    receipt = plan[["label", "group", "clip_fold", "tier"]].assign(
        donors=sizes, raw_p_T2=mean[:, 0], flip_p_T2=mean[:, 1])
    path = HERE / f"targets_fold{fold}.csv"
    if path.exists():
        pd.testing.assert_frame_equal(receipt, pd.read_csv(path).set_index("clip"), atol=1e-14, rtol=0)
    else:
        receipt.to_csv(path)
    margin = torch.tensor(temperature * logit(mean), device="cuda", dtype=torch.float32)
    hints = torch.stack([-margin / 2, margin / 2], dim=-1)
    np.testing.assert_allclose((hints / temperature).softmax(-1)[:, :, 1].cpu(), mean, atol=1e-7, rtol=0)
    return hints


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == .5
    manifest = pd.read_csv(OUT / "manifest.csv")
    dev = manifest.query("dataset == 'rlvs_full' and fold >= 0")
    assert (len(dev), dev.group.nunique()) == (924, 80)
    predictions, runs = [], []
    for fold in range(4):
        train, args = get_data("rlvs_full", fold)
        val = dev.loc[dev.fold.eq(fold), ["clip", "group", "label", "fold"]]
        np.testing.assert_array_equal(val.label, args[3])
        hints = targets(fold, train)
        for seed in SEEDS:
            folder = HERE / "fits" / str(fold) / f"mean_{seed}"
            fit(folder, "kd", seed, *args, hints, epochs=EPOCH, save_epochs=(EPOCH,))
            endpoint = f"epoch_{EPOCH}.pt"
            model = refresh_bn(network(folder, endpoint), args[0])
            assert sum(p.numel() for p in model.parameters()) == 19258
            logits = predict(model, args[2]).double()
            predictions.append(val.assign(seed=seed, method="mean", p=logits.softmax(1)[:, 1].numpy(),
                                          margin=(logits[:, 1] - logits[:, 0]).numpy()))
            runs.append(dict(fold=fold, seed=seed, train_clips=len(train), val_clips=len(val),
                             checkpoint=(folder / endpoint).relative_to(HERE).as_posix()))
    data = pd.concat(predictions, ignore_index=True)
    assert len(data) == 2772 and not data.duplicated(["clip", "seed"]).any()
    data.to_csv(HERE / "predictions.csv.gz", index=False)
    pd.DataFrame(runs).to_csv(HERE / "runs.csv", index=False)


if __name__ == "__main__":
    main()
