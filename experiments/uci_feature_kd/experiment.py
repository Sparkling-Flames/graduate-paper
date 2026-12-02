"""Single-layer feature distillation and four-arm development scoring."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "uci_kd_thesis"
sys.path.insert(0, str(BASE))
import run as uci

FROZEN = BASE / "results"


def data():
    raw, labels, people = uci.read_split("train")
    tr = np.isin(people, uci.TRAIN_SUBJECTS)
    va = np.isin(people, uci.VAL_SUBJECTS)
    assert (tr ^ va).all() and (tr.sum(), va.sum()) == (5902, 1450)
    with np.load(FROZEN / "scaler.npz") as scaler:
        return (uci.normalized(raw[tr], scaler), labels[tr], uci.normalized(raw[va], scaler),
                labels[va], people[va])


def train(out, seed):
    x, y, xv, yv, _ = data()
    teacher = uci.load_model(FROZEN, {"width": 32, "run": "w32_ce_20261120"}).requires_grad_(False)
    hint_layer = teacher.features[:-1]
    with torch.no_grad():
        target = torch.cat([hint_layer(batch) for batch in x.split(256)])
        torch.testing.assert_close(teacher.classifier(target[:32].mean(-1)), teacher(x[:32]))
    energy = target.square().mean()
    assert target.shape == (5902, 64, 64) and torch.isfinite(energy) and energy > 0

    uci.seed_all(seed)
    model = uci.ConvHAR(8)
    feature_layer = model.features[:-1]
    projection = torch.nn.Conv1d(16, 64, 1, bias=False)
    optimizer = torch.optim.Adam([*model.parameters(), *projection.parameters()], lr=0.001)
    orders = np.load(uci.PILOT / "data" / f"epoch_orders_seed{seed}.npy")
    assert orders.shape == (160, len(y))
    folder = out / f"w8_feature_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    best, rows = None, []
    for epoch, order in enumerate(orders, 1):
        model.train()
        totals = np.zeros(2)
        for idx in torch.from_numpy(order).split(128):
            optimizer.zero_grad(set_to_none=True)
            h = feature_layer(x[idx])
            logits = model.classifier(model.features[-1](h).squeeze(-1))
            ce = F.cross_entropy(logits, y[idx])
            hint = F.mse_loss(projection(h), target[idx]) / energy
            (ce + hint).backward()
            optimizer.step()
            totals += np.array([ce.item(), hint.item()]) * len(idx)
        v = uci.metrics(uci.predict(model, xv), yv)
        key = (v["macro_f1"], -v["nll"], -epoch)
        if best is None or key > best:
            best = key
            torch.save(model.state_dict(), folder / "model.pt")
        rows.append(dict(epoch=epoch, train_ce=totals[0]/len(y), train_hint=totals[1]/len(y),
                         val_macro_f1=v["macro_f1"], val_nll=v["nll"]))
        if epoch % 40 == 0:
            print(seed, epoch, flush=True)
    uci.table(folder / "curves.csv", rows)
    uci.save_json(folder / "selected.json", dict(run=folder.name, seed=seed, method="feature",
        width=8, epochs=160, selected_epoch=-best[2], val_macro_f1=best[0],
        teacher_feature_mean_square=energy.item(), completed_utc=uci.stamp()))


def score(out):
    _, _, xv, yv, people = data()
    frozen = json.loads((FROZEN / "freeze.json").read_text())
    assert frozen["train_people"] == uci.TRAIN_SUBJECTS and frozen["val_people"] == uci.VAL_SUBJECTS
    rows, people_rows, deltas = [], [], []
    predictions = dict(person=people, label=yv.numpy())
    for seed in uci.SEEDS:
        paired = {}
        for method in (*uci.METHODS, "feature"):
            base = out if method == "feature" else FROZEN
            name = f"w8_{method}_{seed}"
            record = json.loads((base / name / "selected.json").read_text())
            if method != "feature":
                assert record in frozen["models"]
            model = uci.load_model(base, record)
            assert sum(p.numel() for p in model.parameters()) == 1126
            logits = uci.predict(model, xv)
            predictions[name] = logits.argmax(1).numpy()
            val = uci.metrics(logits, yv)
            with (base / name / "curves.csv").open() as f:
                curve = list(csv.DictReader(f))
            assert len(curve) == record["epochs"] == 160
            best = max(curve, key=lambda r: (float(r["val_macro_f1"]), -float(r["val_nll"]), -int(r["epoch"])))
            assert record["selected_epoch"] == int(best["epoch"])
            np.testing.assert_allclose([val["macro_f1"], val["nll"]],
                                       [float(best["val_macro_f1"]), float(best["val_nll"])], atol=1e-6)
            by_person = []
            for person in sorted(set(people)):
                mask = people == person
                by_person.append(100 * uci.metrics(logits[mask], yv[mask])["macro_f1"])
                people_rows.append(dict(seed=seed, method=method, person=person, windows=int(mask.sum()),
                                        macro_f1=by_person[-1]))
            scores = dict(pooled=100*val["macro_f1"], person_mean=np.mean(by_person),
                          last_pooled=100*float(curve[-1]["val_macro_f1"]))
            paired[method] = scores
            rows.append(dict(seed=seed, method=method, selected_epoch=record["selected_epoch"], **scores))
        for ref in ("kd_ce", "ls"):
            deltas.append(dict(seed=seed, comparison=f"feature_minus_{ref}",
                **{k: v - paired[ref][k] for k, v in paired["feature"].items()}))
    uci.table(out / "scores.csv", rows)
    uci.table(out / "paired.csv", deltas)
    uci.table(out / "per_person.csv", people_rows)
    np.savez_compressed(out / "dev_predictions.npz", **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "score"])
    parser.add_argument("--seed", type=int, choices=uci.SEEDS)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "train":
        if args.seed is None:
            parser.error("choose a paired --seed for training")
        train(args.out, args.seed)
    else:
        score(args.out)
