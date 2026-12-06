"""Paired, source-specific training on the clip manifest, using the training and validation partitions."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from prepare import DATA, HERE, RESULTS

sys.path.insert(0, str(HERE.parents[1] / "studies/har_cnn_20261126/research/round5/cnn_experiments"))
from run_cnn import SEEDS, loss_terms, seed_all

TEACHER_SEED = 20261120
EPOCHS, BATCH = 30, 32


class Model(nn.Module):
    """A video classifier accepting uint8 RGB clips in N,T,H,W,C order."""

    def __init__(self, width):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, width, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(width), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(width, 2 * width, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(2 * width), nn.ReLU(),
            nn.Conv3d(2 * width, 4 * width, 3, stride=(1, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(4 * width), nn.ReLU(),
        )
        self.head = nn.Linear(4 * width, 2)

    def forward(self, frames):
        x = frames.permute(0, 4, 1, 2, 3).float().mul_(1 / 127.5).sub_(1)
        return self.head(self.features(x).mean(dim=(2, 3, 4)))


@torch.inference_mode()
def predict(model, frames):
    """Return unaugmented CPU float32 logits for CUDA-resident uint8 clips."""
    assert frames.is_cuda and frames.dtype == torch.uint8 and frames.shape[1:] == (8, 64, 64, 3)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
        return torch.cat([model(batch).float() for batch in frames.split(BATCH)]).cpu()


def f1_nll(logits, labels):
    confusion = torch.bincount(2 * labels + logits.argmax(1), minlength=4).reshape(2, 2)
    f1 = 2.0 * confusion.diag().double() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return f1.mean().item(), F.cross_entropy(logits, labels).item()


def write_json(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def fit(folder, method, seed, train_x, train_y, val_x, val_y, targets=None,
        *, epochs=EPOCHS, width_override=None, save_epochs=(), learning_rate=.001, head_dropout=0.):
    # An interrupted model restarts from its paired initialisation; complete runs are reusable.
    done = folder / "done.json"
    if done.is_file():
        record = json.loads(done.read_text(encoding="utf-8"))
        assert (record["method"], record["seed"], record["epochs"]) == (method, seed, epochs)
        assert record["width"] == (width_override or (24 if method == "teacher" else 8))
        assert record.get("learning_rate", .001) == learning_rate
        assert record.get("head_dropout", 0.) == head_dropout
        assert all((folder / f"epoch_{e}.pt").is_file() for e in save_epochs)
        assert all((folder / name).is_file() for name in ("best.pt", "last.pt", "curves.csv"))
        return
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    width = width_override or (24 if method == "teacher" else 8)
    model = Model(width).to(device="cuda", memory_format=torch.channels_last_3d)
    if head_dropout:
        # A pre-hook keeps the deployment architecture and checkpoint keys identical.
        model.head.register_forward_pre_hook(lambda layer, args: (F.dropout(args[0],head_dropout,layer.training),))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.0001)
    target_y = train_y.cuda()
    batch_rng = np.random.default_rng(seed + 10000)
    bf16 = torch.cuda.is_bf16_supported()
    loss_name = {"teacher": "ce", "kd": "kd_ce"}.get(method, method)
    assert (targets is not None) == (method == "kd")
    best = None
    rows = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.from_numpy(batch_rng.permutation(len(train_y))).cuda()
        flip = torch.from_numpy(batch_rng.random(len(train_y)) < .5).cuda()
        for indices in order.split(BATCH):
            images, use_flip = train_x[indices], flip[indices]
            images = torch.where(use_flip[:, None, None, None, None], images.flip([3]), images)
            teacher_logits = targets[indices, use_flip.long()] if targets is not None else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(images)
            loss, _, _ = loss_terms(logits.float(), target_y[indices], loss_name, teacher_logits)
            loss.backward()
            optimizer.step()
        train_f1, train_nll = f1_nll(predict(model, train_x), train_y)
        val_logits = predict(model, val_x)
        val_f1, val_nll = f1_nll(val_logits, val_y)
        if not np.isfinite([train_nll, val_nll]).all():
            raise ValueError(f"Nonfinite loss in {folder}, epoch {epoch}")
        rows.append(dict(epoch=epoch, train_f1=train_f1, val_f1=val_f1,
                         train_nll=train_nll, val_nll=val_nll))
        if save_epochs:
            for label in (0, 1):
                rows[-1][f"val_recall_{label}"] = (val_logits[val_y == label].argmax(1) == label).double().mean().item()
        if epoch in save_epochs:
            torch.save(model.state_dict(), folder / f"epoch_{epoch}.pt")
        key = (val_f1, -val_nll, -epoch)
        if best is None or key > best:
            best = key
            torch.save(model.state_dict(), folder / "best.pt")
        if epoch % 10 == 0:
            print(folder.parent.name, folder.name, epoch, f"val F1 {val_f1:.3f}", flush=True)
    torch.save(model.state_dict(), folder / "last.pt")
    pd.DataFrame(rows).to_csv(folder / "curves.csv", index=False)
    write_json(done, dict(method=method, seed=seed, width=width, epochs=epochs, learning_rate=learning_rate, head_dropout=head_dropout, batch=BATCH,
                          selected_epoch=-best[2], val_f1=best[0], val_nll=-best[1],
                          parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic()-start,
                          train_clips=len(train_y), val_clips=len(val_y), cuda=torch.version.cuda,
                          pytorch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), bf16=bf16))


def train(source, work=RESULTS):
    out = work / source
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(work / "manifest.csv")
    source_rows = manifest[(manifest.dataset == source) & manifest.split.isin(["train","val"])]
    assert source_rows["clip"].is_unique and source_rows.visual_group.is_unique
    members = source_rows[["split", "clip", "index", "label"]].to_dict(orient="records")
    membership = out / "training_membership.json"
    if membership.exists():
        if json.loads(membership.read_text(encoding="utf-8")) != members:
            raise ValueError("Existing checkpoints belong to a different training/validation partition")
    else:
        write_json(membership, members)
    frames = np.load(DATA / f"{source}_rgb.npy", mmap_mode="r")

    def get_partition(name):
        rows = source_rows[source_rows.split == name]
        assert set(rows.label) == {0, 1} and rows["index"].is_unique
        x = torch.from_numpy(frames[rows["index"].to_numpy()]).cuda()
        return x, torch.tensor(rows.label.to_numpy(), dtype=torch.long)

    train_x, train_y = get_partition("train")
    val_x, val_y = get_partition("val")
    teacher_dir = out / f"teacher_{TEACHER_SEED}"
    fit(teacher_dir, "teacher", TEACHER_SEED, train_x, train_y, val_x, val_y)
    teacher = Model(24).to(device="cuda", memory_format=torch.channels_last_3d)
    teacher.load_state_dict(torch.load(teacher_dir / "best.pt", map_location="cpu", weights_only=True))
    targets = torch.stack([predict(teacher, train_x), predict(teacher, train_x.flip([3]))], dim=1).cuda()
    del teacher
    for seed in SEEDS:
        for method in ("ce", "ls", "kd"):
            fit(out / f"{method}_{seed}", method, seed, train_x, train_y, val_x, val_y,
                targets if method == "kd" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["hockey", "rlvs"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required; use the project's GPU environment in .venv")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    train(args.source)
