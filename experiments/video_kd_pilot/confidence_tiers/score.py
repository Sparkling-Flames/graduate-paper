"""Evaluate the same epoch-30 students on grouped RLVS and two frozen video sources."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT / "epoch_threshold_review"))
from extend import DATA, MAPS, OUT, SEEDS, get_data, network, predict, refresh_bn


def evaluation_rows(manifest, fold, rich, external):
    rows = {
        "rlvs_dev": manifest.query("dataset == 'rlvs_full' and fold == @fold"),
        "rlvs_internal": manifest.query("dataset == 'rlvs_full' and fold == -1"),
        "owf": manifest.query("dataset == 'owf' and split in ['train', 'val', 'test']"),
        "hockey": manifest.query("dataset == 'hockey' and split == 'test'"),
    }
    mapping = pd.read_csv(HERE / "mappings" / f"fold{fold}.csv")
    low = mapping[mapping.tier.eq(0)].groupby("label").true_p_T2.max()
    high = mapping[mapping.tier.eq(1)].groupby("label").true_p_T2.min()
    assert (low <= high).all()
    cutpoints = (low + high) / 2
    train = manifest.query("dataset == 'rlvs_full' and fold >= 0 and fold != @fold")
    assert set(mapping["clip"]) == set(train["clip"])
    output = {}
    for source, target in rows.items():
        assert target["clip"].is_unique and set(train.group).isdisjoint(target.group)
        columns = ["clip", "group", "label"]
        part = target[columns + ["dataset", "index"]].copy()
        if source in ("rlvs_dev", "rlvs_internal"):
            teacher = rich[rich.fold.eq(fold)].set_index("clip").loc[part["clip"]]
            true_margin = (2 * part.label.to_numpy()[:, None] - 1) * teacher[["raw", "flip"]].to_numpy()
            confidence = expit(true_margin / 2).mean(axis=1)
            part["eval_tier"] = np.where(confidence >= part.label.map(cutpoints), "high", "low")
            part["teacher_p"] = expit(teacher.raw.to_numpy())
        else:
            teacher = external[external.fold.eq(fold) & external.source.eq(source)].set_index("clip").loc[part["clip"]]
            part["eval_tier"] = pd.NA
            part["teacher_p"] = teacher.teacher.to_numpy()
        np.testing.assert_array_equal(teacher[["group", "label"]], part[["group", "label"]])
        output[source] = part
    return output


def checkpoint(fold, method, seed):
    if method == "ce":
        experiment = PILOT / "epoch_threshold_review"
    elif method.startswith("tier"):
        experiment = HERE
    else:
        experiment = PILOT / "pretrained_teacher"
    return experiment / "fits" / str(fold) / f"{method}_{seed}" / "epoch_30.pt"


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    manifest = pd.read_csv(OUT / "manifest.csv")
    rich = pd.read_csv(PILOT / "pretrained_teacher/teacher_logits.csv.gz")
    external = pd.read_csv(PILOT / "temperature_review/external_predictions.csv.gz").query(
        "method == 'kd' and seed == 20261121"
    )
    methods = ["ce", "kd", *[f"shuffle{k}" for k in MAPS], *[f"tier{k}" for k in MAPS]]
    records, weights = [], []
    for fold in range(4):
        _, (train_x, _, dev_x, _) = get_data("rlvs_full", fold)
        rows = evaluation_rows(manifest, fold, rich, external)
        images = {"rlvs_dev": dev_x}
        for source, part in rows.items():
            if source != "rlvs_dev":
                cache = np.load(DATA / f"{part.dataset.iloc[0]}_rgb.npy", mmap_mode="r")
                images[source] = torch.from_numpy(cache[part["index"].to_numpy()]).cuda()
        for method in methods:
            for seed in SEEDS:
                path = checkpoint(fold, method, seed)
                model = refresh_bn(network(path.parent, path.name), train_x)
                assert sum(p.numel() for p in model.parameters()) == 19258
                weights.append(dict(fold=fold, seed=seed, method=method, epoch=30,
                                    checkpoint=path.relative_to(PILOT).as_posix()))
                for source, part in rows.items():
                    logits = predict(model, images[source]).double()
                    records.append(part.drop(columns=["dataset", "index"]).assign(
                        source=source, fold=fold, seed=seed, method=method,
                        p=logits.softmax(1)[:, 1].numpy(), margin=(logits[:, 1] - logits[:, 0]).numpy(),
                    ))
        print(f"scored fold {fold}", flush=True)
    scores = pd.concat(records, ignore_index=True)
    assert len(weights) == 96 and len(scores) == 24 * (924 + 4 * (209 + 563 + 157))
    assert not scores.duplicated(["source", "fold", "seed", "method", "clip"]).any()
    assert np.isfinite(scores[["p", "margin", "teacher_p"]]).all().all()
    scores.to_csv(HERE / "predictions.tmp", index=False, compression="gzip")
    (HERE / "predictions.tmp").replace(HERE / "predictions.csv.gz")
    pd.DataFrame(weights).to_csv(HERE / "scored_weights.csv", index=False)


if __name__ == "__main__":
    main()
