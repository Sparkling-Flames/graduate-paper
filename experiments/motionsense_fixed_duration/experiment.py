"""Train and evaluate matched-label-duration MotionSense models."""
import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/label_budget_kd"))
from run import CHANNELS, CODES, DEV, TRAIN, read_people, standardize
from run_cnn import ConvHAR, SEEDS, loss_terms, predict, seed_all

GROUPS = {"A": (1, 13, 7, 20), "B": (4, 16, 10, 23),
          "C": (6, 15, 8, 21), "D": (11, 17, 12, 24)}
TRIALS = [(1, 2), (3, 4), (7, 8), (9, 16), (5, 13), (6, 14)]
ARCHIVE = ROOT / "data/MotionSense_A_DeviceMotion.zip"
TEACHER_SEED = 20261120


def block_clips(archive, ids):
    clips, records = {}, []
    for pos, person in enumerate(ids):
        for label, trials in enumerate(TRIALS):
            for rep, trial in enumerate(trials):
                entry = f"A_DeviceMotion_data/{CODES[label]}_{trial}/sub_{person}.csv"
                with archive.open(entry) as stream:
                    raw = pd.read_csv(stream, usecols=CHANNELS)[CHANNELS].to_numpy(dtype=np.float32)
                start = (len(raw) - 768) // 2
                assert start >= 0
                key = (pos, label, rep)
                clips[key] = raw[start:start + 768].copy()
                records.append(dict(pos=pos, label=label, rep=rep, person=person, trial=trial,
                                    entry=entry, start=start, stop=start + 768, samples=len(raw)))
    return clips, pd.DataFrame(records)


def conditions(frame):
    pairs = frame.pos // 2
    rotations = (frame.pos + frame.label + frame.rep) % 2
    for count, assignment in [(2, pairs), (4, rotations)]:
        for variant in (0, 1):
            selected = frame[assignment == variant]
            assert selected.person.nunique() == count and len(selected) == 24
            assert (selected.groupby(["label", "rep"]).size() == 2).all()
            yield f"{count}{'ab'[variant]}", selected


def tensors(clips, selected):
    raw = np.stack([clips[k] for k in selected[["pos", "label", "rep"]].itertuples(index=False, name=None)])
    mean = raw.mean((0, 1), dtype=np.float64).reshape(1, 9, 1)
    scale = raw.std((0, 1), dtype=np.float64).reshape(1, 9, 1)
    assert np.isfinite(raw).all() and (scale > 0).all()
    windows = np.lib.stride_tricks.sliding_window_view(raw, 128, axis=1)[:, ::64].reshape(-1, 9, 128)
    labels = torch.tensor(np.repeat(selected.label.to_numpy(), 11), dtype=torch.long)
    assert windows.shape == (264, 9, 128) and torch.bincount(labels).tolist() == [44] * 6
    return standardize(windows, mean, scale), labels, mean, scale


def fit(x, y, method, seed, logits=None):
    seed_all(seed)
    teacher = method == "ce"
    model = ConvHAR(32 if teacher else 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = np.random.default_rng(seed + 10000).integers(len(y), size=(320 if teacher else 640, 64))
    for batch in torch.from_numpy(batches):
        optimizer.zero_grad(set_to_none=True)
        target = None if logits is None else logits[batch]
        loss, _, _ = loss_terms(model(x[batch]), y[batch], method, target)
        loss.backward()
        optimizer.step()
    return model.eval()


def train(out, blocks):
    with ZipFile(ARCHIVE) as archive:
        for block in blocks:
            clips, frame = block_clips(archive, GROUPS[block])
            for name, selected in conditions(frame):
                folder = out / block / name
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "models.pt").is_file():
                    continue
                selected.to_csv(folder / "segments.csv", index=False)
                x, y, mu, sd = tensors(clips, selected)
                np.savez(folder / "scaler.npz", mean=mu, scale=sd)
                teacher = fit(x, y, "ce", TEACHER_SEED)
                logits = predict(teacher, x)
                states = {"teacher": teacher.state_dict()}
                for seed in SEEDS:
                    for method in ("ls", "kd_ce"):
                        model = fit(x, y, method, seed, logits if method == "kd_ce" else None)
                        states[f"{method}_{seed}"] = model.state_dict()
                torch.save(states, folder / "models.partial")
                (folder / "models.partial").replace(folder / "models.pt")
                print("trained", block, name, flush=True)


def evaluate(out):
    assert all((out / b / n / "models.pt").is_file() for b in GROUPS for n in ("2a", "2b", "4a", "4b"))
    with ZipFile(ARCHIVE) as archive:
        x, y, people, _ = read_people(archive, TRAIN | DEV, True)
    for block, ids in GROUPS.items():
        mask = ~np.isin(people, ids)
        assert set(people[mask]) == DEV | (TRAIN - set(ids))
        for name in ("2a", "2b", "4a", "4b"):
            folder = out / block / name
            with np.load(folder / "scaler.npz") as scaler:
                xe = standardize(x[mask], scaler["mean"], scaler["scale"])
            predictions = dict(labels=y.numpy()[mask], people=people[mask])
            for key, state in torch.load(folder / "models.pt", weights_only=True).items():
                model = ConvHAR(32 if key == "teacher" else 8)
                model.load_state_dict(state)
                predictions[key] = predict(model, xe, batch=256).argmax(1).numpy().astype(np.int8)
            np.savez_compressed(folder / "predictions.npz", **predictions)
    (out / "environment.json").write_text(json.dumps(dict(python=sys.version, numpy=np.__version__,
        pandas=pd.__version__, torch=torch.__version__, cpu_threads=torch.get_num_threads()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--blocks", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    assert set(p for ids in GROUPS.values() for p in ids) == TRAIN and not TRAIN & DEV
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "train":
        train(args.out, args.blocks)
    else:
        evaluate(args.out)
