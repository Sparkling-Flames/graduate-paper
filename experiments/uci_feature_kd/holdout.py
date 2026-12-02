"""Select epochs on inner subjects, refit on all 17, then evaluate the fixed models."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import HERE, FROZEN, data, uci

OUT = HERE / "holdout_results"
OUTER = [5, 11, 17, 23]
TEACHER = 20261120
METHODS = (*uci.METHODS, "feature")


def subset(raw, labels, people, phase):
    training = ~np.isin(people, OUTER)
    if phase == "inner":
        training &= ~np.isin(people, uci.VAL_SUBJECTS)
    selection = np.isin(people, uci.VAL_SUBJECTS if phase == "inner" else OUTER)
    assert list(np.array(sorted(uci.TRAIN_SUBJECTS))[[1, 5, 9, 13]]) == OUTER
    assert len(set(people[training])) == (13 if phase == "inner" else 17)
    assert not (training & selection).any()
    raw_train = raw[training]
    scaler = dict(mean=raw_train.mean((0, 2), dtype=np.float64, keepdims=True),
                  scale=raw_train.std((0, 2), dtype=np.float64, keepdims=True))
    return uci.normalized(raw_train, scaler), labels[training], selection, scaler


def path(phase, method, seed):
    return OUT / phase / f"{method}_{seed}"


def load(folder, method, file="model.pt"):
    model = uci.ConvHAR(32 if method == "teacher" else 8)
    model.load_state_dict(torch.load(folder / file, map_location="cpu", weights_only=True))
    return model.eval()


def teacher_targets(x, method, phase):
    if method not in ("feature", "kd_ce"):
        return None
    teacher = load(path(phase, "teacher", TEACHER), "teacher").to(x.device)
    with torch.no_grad():
        if method == "kd_ce":
            return uci.predict(teacher, x)
        target = torch.cat([teacher.features[:-1](b) for b in x.split(256)])
        assert target.shape == (len(x), 64, 64)
        torch.testing.assert_close(teacher.classifier(target[:32].mean(-1)), teacher(x[:32]))
        return target


def fit(phase, method, seed, x, y, val, target):
    folder = path(phase, method, seed)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "selected.json").is_file():
        return
    epochs = 80 if method == "teacher" else 160
    fixed = None
    if phase == "refit":
        fixed = json.loads((path("inner", method, seed) / "selected.json").read_text())["epoch"]
        if method == "teacher":
            epochs = fixed
    uci.seed_all(seed)
    model = uci.ConvHAR(32 if method == "teacher" else 8).to(x.device)
    params = list(model.parameters())
    if method == "feature":
        features = model.features[:-1]
        projection = torch.nn.Conv1d(16, 64, 1, bias=False).to(x.device)
        energy = target.square().mean()
        assert torch.isfinite(energy) and energy > 0
        params.extend(projection.parameters())
    optimizer = torch.optim.Adam(params, lr=0.001)
    rng = np.random.default_rng(seed)
    best, rows = None, []
    for ep in range(1, epochs + 1):
        model.train()
        total_ce = 0.
        for idx in torch.from_numpy(rng.permutation(len(y))).to(x.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            if method == "feature":
                h = features(x[idx])
                logits = model.classifier(model.features[-1](h).squeeze(-1))
                ce = F.cross_entropy(logits, y[idx])
                loss = ce + F.mse_loss(projection(h), target[idx]) / energy
            else:
                logits = model(x[idx])
                loss, ce, _ = uci.loss_terms(logits, y[idx], "ce" if method == "teacher" else method,
                                             None if target is None else target[idx])
            loss.backward()
            optimizer.step()
            total_ce += ce.item() * len(idx)
        row = dict(epoch=ep, train_ce=total_ce/len(y))
        if phase == "inner":
            m = uci.metrics(uci.predict(model, val[0]).cpu(), val[1])
            key = (m["macro_f1"], -m["nll"], -ep)
            row.update(val_macro_f1=m["macro_f1"], val_nll=m["nll"])
            if best is None or key > best:
                best = key
                torch.save(model.state_dict(), folder / "model.pt")
        elif ep == fixed:
            torch.save(model.state_dict(), folder / "model.pt")
        rows.append(row)
    if phase == "refit" and method != "teacher":
        torch.save(model.state_dict(), folder / "last.pt")
    uci.table(folder / "curves.csv", rows)
    uci.save_json(folder / "selected.json", dict(epoch=fixed if fixed else -best[2], finished=uci.stamp(),
        device=str(x.device), torch=str(torch.__version__)))
    print(phase, method, seed, "done", flush=True)


def train(method, device, seeds):
    raw, labels, people = uci.read_split("train")
    for phase in ("inner", "refit"):
        x, y, mask, scaler = subset(raw, labels, people, phase)
        x, y = x.to(device), y.to(device)
        val = (uci.normalized(raw[mask], scaler).to(device), labels[mask]) if phase == "inner" else None
        target = teacher_targets(x, method, phase)
        for seed in ([TEACHER] if method == "teacher" else seeds):
            fit(phase, method, seed, x, y, val, target)


def audit_first():
    x, y, xv, yv, _ = data()
    rows, late = [], []
    for method in METHODS:
        base = HERE / "results" if method == "feature" else FROZEN
        for seed in uci.SEEDS:
            name = f"w8_{method}_{seed}"
            model = load(base / name, method)
            mt, mv = [uci.metrics(uci.predict(model, tensor), labels) for tensor, labels in [(x,y), (xv,yv)]]
            rows.append(dict(method=method, seed=seed, train_f1=100*mt["macro_f1"],
                             dev_f1=100*mv["macro_f1"], train_ce=mt["nll"], dev_ce=mv["nll"]))
            if method == "feature":
                with (base / name / "curves.csv").open() as fp:
                    curve = list(csv.DictReader(fp))
                for start in (61, 141):
                    span = curve[start-1:start+19]
                    assert len(span) == 20 and int(span[-1]["epoch"]) == start + 19
                    late.append(dict(seed=seed, first_epoch=start, train_ce=np.mean([float(r["train_ce"]) for r in span]),
                        dev_ce=np.mean([float(r["val_nll"]) for r in span]),
                        dev_f1=100*np.mean([float(r["val_macro_f1"]) for r in span])))
    uci.table(OUT / "first_split_fit.csv", rows)
    uci.table(OUT / "first_split_late.csv", late)


def evaluate():
    runs = [(m,s) for m in METHODS for s in uci.SEEDS] + [("teacher",TEACHER)]
    assert all((path("refit",m,s) / "selected.json").exists() for m,s in runs)
    raw, labels, people = uci.read_split("train")
    x,y,mask,scale = subset(raw, labels, people, "refit")
    xv, yv, pv = uci.normalized(raw[mask],scale), labels[mask], people[mask]
    np.savez(OUT / "refit_scaler.npz", **scale)
    preds = dict(labels=yv.numpy(), people=pv)
    means, persons, classes = [], [], []
    for m,s in runs:
        folder = path("refit",m,s)
        selected = json.loads((folder / "selected.json").read_text())["epoch"]
        for version in (["model"] if m == "teacher" else ["model","last"]):
            model = load(folder, m, version+".pt")
            logits = uci.predict(model,xv)
            preds[f"{m}_{s}_{version}"] = logits.argmax(1).numpy()
            a = uci.metrics(logits,yv)
            b = uci.metrics(uci.predict(model,x),y)
            meta = dict(method=m,seed=s,checkpoint=version,epoch=selected if version=="model" else 160)
            f1s = []
            for person in OUTER:
                which = pv==person
                f1s.append(100*uci.metrics(logits[which],yv[which])["macro_f1"])
                persons.append(dict(**meta,person=person,windows=int(which.sum()),f1=f1s[-1]))
            means.append(dict(**meta,pooled=100*a["macro_f1"],person_mean=np.mean(f1s),train_f1=100*b["macro_f1"],
                              train_ce=b["nll"],outer_ce=a["nll"]))
            for activity,f1 in zip(uci.CLASSES,a["class_f1"]):
                classes.append(dict(**meta,activity=activity,f1=100*f1))
    np.savez_compressed(OUT / "predictions.npz",**preds)
    for filename,rows in [("scores",means),("people",persons),("classes",classes)]:
        uci.table(OUT / (filename+".csv"),rows)
    refit_ids = sorted(set(map(int, people[~mask])))
    uci.save_json(OUT / "split.json",dict(train=sorted(set(refit_ids).difference(uci.VAL_SUBJECTS)),
        selection=uci.VAL_SUBJECTS,refit=refit_ids,evaluation=OUTER,
        refit_windows=len(y),evaluation_windows=len(yv),torch=str(torch.__version__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["teacher", *METHODS, "audit", "evaluate"])
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    p.add_argument("--seed", type=int, choices=uci.SEEDS, help="train a single student seed")
    args = p.parse_args()
    task = args.task
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA is unavailable in this interpreter; see docs/HAR环境.md")
        OUT = HERE / "holdout_results_cuda"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True,exist_ok=True)
    if task == "evaluate":
        evaluate()
    elif task == "audit":
        audit_first()
    else:
        train(task, device, [args.seed] if args.seed is not None else uci.SEEDS)
