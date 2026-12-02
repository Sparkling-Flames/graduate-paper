"""Train the thesis cohort, freeze checkpoints, evaluate UCI HAR, or time inference."""
import argparse
import csv
import io
import json
import os
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = ROOT / "studies/har_cnn_20261126/research/round5/cnn_experiments"
sys.path.insert(0, str(PILOT))
from run_cnn import ConvHAR, SEEDS, TRAIN_SUBJECTS, VAL_SUBJECTS, loss_terms, metrics, predict, seed_all

CHANNELS = [f"{sensor}_{axis}" for sensor in ("body_acc", "body_gyro", "total_acc") for axis in "xyz"]
CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
METHODS = ("ce", "ls", "kd_ce")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_split(split):
    with zipfile.ZipFile(ROOT / "data/UCI-HAR.zip") as outer:
        archive = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    with zipfile.ZipFile(archive) as inner:
        def read(name, dtype):
            with inner.open(f"UCI HAR Dataset/{split}/{name}_{split}.txt") as fp:
                return np.loadtxt(fp, dtype=dtype)
        signals = np.stack([read(f"Inertial Signals/{c}", np.float32) for c in CHANNELS], axis=1)
        labels = torch.from_numpy(read("y", np.int64) - 1)
        people = read("subject", np.int64)
    assert signals.shape == (len(people), 9, 128) and len(labels) == len(people)
    assert np.isfinite(signals).all() and set(labels.tolist()) == set(range(6))
    return signals, labels, people


def normalized(x, scaler):
    return torch.from_numpy(np.ascontiguousarray((x - scaler["mean"]) / scaler["scale"], dtype=np.float32))


def load_model(out, record):
    model = ConvHAR(record["width"])
    model.load_state_dict(torch.load(out / record["run"] / "model.pt", weights_only=True))
    return model.eval()


def fit(out, method, seed, width, epochs, train_x, train_y, val_x, val_y, targets=None):
    name = f"w{width}_{method}_{seed}"
    folder = out / name
    folder.mkdir(exist_ok=True)
    if (folder / "selected.json").is_file():
        return json.loads((folder / "selected.json").read_text())
    seed_all(seed)
    model = ConvHAR(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    orders = np.load(PILOT / "data" / f"epoch_orders_seed{seed}.npy")
    assert orders.shape[1] == len(train_y) and orders.shape[0] >= epochs
    best_key = None
    rows = []
    for epoch, order in enumerate(orders[:epochs], 1):
        model.train()
        total = 0.0
        for idx in torch.from_numpy(order).split(128):
            optimizer.zero_grad(set_to_none=True)
            scores = model(train_x[idx])
            loss = loss_terms(scores, train_y[idx], method, None if targets is None else targets[idx])[0]
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        val = metrics(predict(model, val_x), val_y)
        key = (val["macro_f1"], -val["nll"], -epoch)
        if best_key is None or key > best_key:
            best_key = key
            torch.save(model.state_dict(), folder / "model.pt")
        rows.append(dict(epoch=epoch, train_loss=total / len(train_y),
                         val_macro_f1=val["macro_f1"], val_nll=val["nll"]))
        if epoch == 1 or epoch % 40 == 0:
            print(name, epoch, round(val["macro_f1"], 4), flush=True)
    table(folder / "curves.csv", rows)
    record = dict(run=name, method=method, seed=seed, width=width, epochs=epochs,
                  selected_epoch=-best_key[2], val_macro_f1=best_key[0], completed_utc=stamp())
    save_json(folder / "selected.json", record)
    return record


def train(out):
    if (out / "freeze.json").exists():
        raise SystemExit("Training cohort already frozen. Choose a fresh --out to retrain.")
    x, y, people = read_split("train")
    tr, va = np.isin(people, TRAIN_SUBJECTS), np.isin(people, VAL_SUBJECTS)
    assert tr.sum() == 5902 and va.sum() == 1450 and (tr ^ va).all()
    mean = x[tr].mean((0, 2), dtype=np.float64, keepdims=True)
    scale = x[tr].std((0, 2), dtype=np.float64, keepdims=True)
    assert (scale > 0).all()
    # Both the cached minibatch orders and frozen teacher targets use official row order.
    historical = np.load(PILOT.parents[1] / "round3/experiments/cnn_pilot/data/train_val.npz")
    train_x, val_x = [normalized(x[m], dict(mean=mean, scale=scale)) for m in (tr, va)]
    for key, mask, tensor in [("train", tr, train_x), ("val", va, val_x)]:
        assert np.array_equal(np.flatnonzero(mask), historical[f"index_{key}"])
        assert np.array_equal(y[mask].numpy(), historical[f"y_{key}"])
        np.testing.assert_allclose(tensor.numpy(), historical[f"x_{key}"], atol=1e-6, rtol=1e-6)
    np.savez(out / "scaler.npz", mean=mean, scale=scale)
    data = (train_x, y[tr], val_x, y[va])
    teacher = fit(out, "ce", 20261120, 32, 80, *data)
    targets = predict(load_model(out, teacher), train_x)
    records = [teacher]
    for seed in SEEDS:
        for method in METHODS:
            records.append(fit(out, method, seed, 8, 160, *data,
                               targets=targets if method == "kd_ce" else None))
    save_json(out / "freeze.json", dict(frozen_utc=stamp(), torch=str(torch.__version__),
              numpy=np.__version__, python=platform.python_version(), channels=CHANNELS,
              train_people=TRAIN_SUBJECTS, val_people=VAL_SUBJECTS, models=records))


def evaluate(out, frozen):
    # Verify the chosen weights against validation curves before touching test windows.
    official_x, official_y, train_people = read_split("train")
    mask = np.isin(train_people, VAL_SUBJECTS)
    val_x = normalized(official_x[mask], np.load(out / "scaler.npz"))
    for record in frozen["models"]:
        with (out / record["run"] / "curves.csv").open() as fp:
            curve = list(csv.DictReader(fp))
        assert len(curve) == record["epochs"]
        best = max(curve, key=lambda r: (float(r["val_macro_f1"]), -float(r["val_nll"]), -int(r["epoch"])))
        assert int(best["epoch"]) == record["selected_epoch"]
        val = metrics(predict(load_model(out, record), val_x), official_y[mask])
        np.testing.assert_allclose([val["macro_f1"], val["nll"]],
                                   [float(best["val_macro_f1"]), float(best["val_nll"])], atol=1e-6)
    receipt = out / "first_test.json"
    if not receipt.exists():
        save_json(receipt, dict(opened_utc=stamp(), frozen_utc=frozen["frozen_utc"]))
    x, y, people = read_split("test")
    assert len(y) == 2947 and len(set(people)) == 9
    assert not set(people).intersection(TRAIN_SUBJECTS + VAL_SUBJECTS)
    test_x = normalized(x, np.load(out / "scaler.npz"))
    overall, by_person, by_class, confusion = [], [], [], []
    predictions = dict(subject=people, label=y.numpy())
    for record in frozen["models"]:
        model = load_model(out, record)
        logits = predict(model, test_x)
        predictions[record["run"]] = logits.argmax(1).numpy()
        m = metrics(logits, y)
        base = {k: record[k] for k in ("run", "method", "width", "seed")}
        overall.append(dict(**base, macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                            parameters=sum(p.numel() for p in model.parameters()),
                            weight_bytes=(out / record["run"] / "model.pt").stat().st_size))
        for subject in np.unique(people):
            mask = people == subject
            pm = metrics(logits[mask], y[mask])
            by_person.append(dict(**base, person=int(subject), windows=int(mask.sum()),
                                  macro_f1=pm["macro_f1"], accuracy=pm["accuracy"]))
        for i, label in enumerate(CLASSES):
            by_class.append(dict(**base, activity=label, windows=sum(m["confusion"][i]), f1=m["class_f1"][i]))
            confusion.append(dict(**base, actual=label, **dict(zip(CLASSES, m["confusion"][i]))))
    for name, rows in [("overall", overall), ("by_person", by_person), ("by_class", by_class), ("confusion", confusion)]:
        table(out / f"{name}.csv", rows)
    np.savez_compressed(out / "predictions.npz", **predictions)
    first = json.loads(receipt.read_text())
    if "completed_utc" not in first:
        save_json(receipt, dict(**first, completed_utc=stamp(), people=np.unique(people).tolist(), windows=len(y)))


@torch.inference_mode()
def benchmark(out, frozen):
    x, _, people = read_split("train")
    windows = normalized(x[np.isin(people, VAL_SUBJECTS)][:64], np.load(out / "scaler.npz")).split(1)
    records = [r for r in frozen["models"] if r["width"] == 32 or r["seed"] == SEEDS[0]]
    models = [load_model(out, r) for r in records]
    elapsed = [[] for _ in models]
    for n in range(2200):
        window = windows[n % len(windows)]
        for offset in range(len(models)):
            i = (n + offset) % len(models)
            begin = time.perf_counter_ns()
            models[i](window)
            end = time.perf_counter_ns()
            if n >= 200:
                elapsed[i].append((end - begin) / 1000)
    table(out / "latency_us.csv", [dict(zip([r["run"] for r in records], row)) for row in zip(*elapsed)])
    table(out / "latency_summary.csv", [dict(run=r["run"], median_us=np.median(values),
          p95_us=np.percentile(values, 95)) for r, values in zip(records, elapsed)])
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    save_json(out / "benchmark.json", dict(cpu=cpu, os=platform.platform(), torch=str(torch.__version__),
              threads=2, interop_threads=1, warmup=200, repetitions=2000, batch=1, dtype="float32", measured_utc=stamp()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "test", "benchmark"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        train(args.out)
    else:
        frozen = json.loads((args.out / "freeze.json").read_text())
        assert len(frozen["models"]) == 10
        if args.stage == "test":
            evaluate(args.out, frozen)
        else:
            benchmark(args.out, frozen)
