"""Matched UCI-only and UCI+MotionSense five-class CNN distillation."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "uci_kd_thesis"))
import run as thesis
sys.path.insert(0, str(HERE.parent / "exploration_20261127/pooling"))
from run_pooling import CLASSES, MOTION_TRAIN, MOTION_VAL, read_motion

MOTION_TEST = {3, 9, 18, 22}
ARMS = ("uci", "joint")
EPOCHS, STEPS = 80, 48


def channels(body, gyro, gravity):
    return np.concatenate((body, gyro, gravity), axis=2).transpose(0, 2, 1)


def uci(split):
    x, y, p = thesis.read_split(split)
    x[:, 6:] -= x[:, :3]
    keep = y.numpy() < 5
    return x[keep], y.numpy()[keep], p[keep]


def standardized(data, scaler, people):
    x, y, p = data
    mask = np.isin(p, list(people))
    assert set(p[mask]) == set(people) and set(y[mask]) == set(range(5))
    return thesis.normalized(x[mask], scaler), torch.from_numpy(y[mask]), p[mask]


def network(width):
    model = thesis.ConvHAR(width)
    model.classifier = nn.Linear(2 * width, 5)
    return model


def loaded(out, run):
    model = network(run["width"])
    model.load_state_dict(torch.load(out / run["name"] / "model.pt", weights_only=True))
    return model.eval()


def f1_scores(y, pred):
    cm = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * cm.diagonal(), den, out=np.zeros(5), where=den > 0)


def batch_indices(labels, seed):
    # Independent streams ensure the identical UCI anchor half in both training arms.
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in range(5)]
    return np.stack([rng.choice(g, (EPOCHS, STEPS, 10)) for g in groups], axis=2).reshape(EPOCHS, STEPS, 50)


def fit(out, arm, method, seed, width, train_x, train_y, anchor_count, val, targets=None):
    name = f"{arm}_w{width}_{method}_{seed}"
    folder = out / name
    folder.mkdir(exist_ok=True)
    if (folder / "selected.json").exists():
        return json.loads((folder / "selected.json").read_text())
    thesis.seed_all(seed)
    model = network(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    anchor = batch_indices(train_y.numpy()[:anchor_count], seed)
    extra = batch_indices(train_y.numpy()[anchor_count:], seed + 100000)
    batches = torch.from_numpy(np.concatenate((anchor, anchor_count + extra), axis=2))
    assert torch.equal(train_y[batches[0, 0, :50]], train_y[batches[0, 0, 50:]])
    best = None
    curves = []
    for epoch, batch_list in enumerate(batches, 1):
        model.train()
        for ids in batch_list:
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[ids])
            loss = thesis.loss_terms(logits, train_y[ids], method, None if targets is None else targets[ids])[0]
            loss.backward()
            optimizer.step()
        logits = thesis.predict(model, val[0])
        f1 = float(f1_scores(val[1].numpy(), logits.argmax(1).numpy()).mean())
        nll = nn.functional.cross_entropy(logits, val[1]).item()
        key = (f1, -nll, -epoch)
        curves.append(dict(epoch=epoch, macro_f1=f1, nll=nll))
        if best is None or key > best:
            best = key
            torch.save(model.state_dict(), folder / "model.pt")
    thesis.table(folder / "curves.csv", curves)
    rec = dict(name=name, arm=arm, method=method, seed=seed, width=width, epoch=-best[2], val_f1=best[0])
    thesis.save_json(folder / "selected.json", rec)
    print(name, "selected", -best[2], round(best[0], 4), flush=True)
    return rec


def development(scaler):
    u = uci("train")
    m = read_motion(channels, people=MOTION_TRAIN | MOTION_VAL)
    return {k: standardized(data, scaler, people) for k, data, people in [
        ("uci_train", u, thesis.TRAIN_SUBJECTS), ("uci_val", u, thesis.VAL_SUBJECTS),
        ("ms_train", m, MOTION_TRAIN), ("ms_val", m, MOTION_VAL)]}


def train(out):
    if (out / "freeze.json").exists():
        raise SystemExit("Already frozen. Choose a new --out for fresh training.")
    x, _, p = uci("train")
    train_x = x[np.isin(p, thesis.TRAIN_SUBJECTS)]
    scaler = dict(mean=train_x.mean((0, 2), dtype=np.float64, keepdims=True),
                  scale=train_x.std((0, 2), dtype=np.float64, keepdims=True))
    assert (scaler["scale"] > 0).all()
    np.savez(out / "scaler.npz", **scaler)
    dev = development(scaler)
    assert [len(dev[k][1]) for k in ("uci_train","uci_val","ms_train","ms_val")] == [4776,1169,12851,3374]
    base_x, base_y, _ = dev["uci_train"]
    records = []
    for arm in ARMS:
        other_x, other_y, _ = dev["ms_train" if arm == "joint" else "uci_train"]
        inputs = torch.cat([base_x, other_x]), torch.cat([base_y, other_y]), len(base_y), dev["uci_val"]
        teacher = fit(out, arm, "ce", 20261120, 32, *inputs)
        records.append(teacher)
        targets = thesis.predict(loaded(out, teacher), inputs[0])
        for seed in thesis.SEEDS:
            for method in thesis.METHODS:
                records.append(fit(out, arm, method, seed, 8, *inputs,
                                   targets=targets if method == "kd_ce" else None))
    thesis.save_json(out / "freeze.json", dict(time=thesis.stamp(), torch=str(torch.__version__), models=records))


def evaluate(out):
    frozen = json.loads((out / "freeze.json").read_text())
    assert len(frozen["models"]) == 20
    scaler = np.load(out / "scaler.npz")
    dev = development(scaler)
    test = uci("test")
    ids = set(test[2])
    assert len(ids) == 9 and not ids.intersection(thesis.TRAIN_SUBJECTS + thesis.VAL_SUBJECTS)
    assert not MOTION_TEST.intersection(MOTION_TRAIN | MOTION_VAL)
    dev["uci_test"] = standardized(test, scaler, ids)
    dev["ms_test"] = standardized(read_motion(channels, people=MOTION_TEST), scaler, MOTION_TEST)
    rows = []
    predictions = {}
    for split, (x, y, people) in dev.items():
        truth = y.numpy()
        predictions.update({split + "_labels":truth, split + "_persons":people})
        for rec in frozen["models"]:
            model = loaded(out, rec)
            pred = thesis.predict(model, x).argmax(1).numpy()
            predictions[split + "_" + rec["name"]] = pred
            for person in ["all", *np.unique(people)]:
                mask = np.ones(len(y), dtype=bool) if person == "all" else people == person
                per_class = f1_scores(truth[mask], pred[mask])
                rows.append(dict(**rec, split=split, person=person, windows=int(mask.sum()),
                                 macro_f1=per_class.mean(), **dict(zip(CLASSES, per_class))))
                if person == "all" and split == "uci_val":
                    np.testing.assert_allclose(per_class.mean(), rec["val_f1"], atol=1e-9)
    np.savez_compressed(out / "predictions.npz", **predictions)
    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    overall = df[df.person == "all"].pivot(index=["width","method","seed","split"], columns="arm", values="macro_f1")
    overall["joint_minus_uci_pp"] = 100 * (overall["joint"] - overall["uci"])
    overall.to_csv(out / "paired.csv")
    means = overall.groupby(["width","method","split"]).mean()
    means.to_csv(out / "means.csv")
    print(means.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train","evaluate"))
    parser.add_argument("--out", type=Path, default=HERE/"results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    (train if args.stage == "train" else evaluate)(args.out)
