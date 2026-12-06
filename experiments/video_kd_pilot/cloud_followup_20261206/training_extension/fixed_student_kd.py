"""Development-only KD training using the repository's unmodified 19,258-param student.

No input matching is performed here. Teacher raw/flip targets must already correspond
to the documented teacher views. CPU runs are paired with CPU CE runs, not old CUDA runs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


GRID = (5, 10, 15, 20, 30, 45, 60)
STUDENT_PARAMETERS = 19258
_REFERENCES = {}


def reference_module(repo):
    """Import the canonical implementation, without copying/changing its Model."""
    repo = Path(repo).resolve()
    if repo not in _REFERENCES:
        pilot = repo / "experiments/video_kd_pilot"
        sys.path.insert(0, str(pilot))
        name = "_canonical_video_train_" + hashlib.sha256(str(repo).encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, pilot / "train.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _REFERENCES[repo] = module
    return _REFERENCES[repo]


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 60
    temperature: float = 2.0
    ce_weight: float = 0.5
    logit_weight: float = 0.5
    feature_weight: float = 0.0
    kd_until_epoch: int | None = None  # KD active through this inclusive epoch.
    selection_epochs: tuple[int, ...] = GRID
    refresh_bn: bool = True
    train_metrics: bool = False
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001

    def validate(self):
        weights = (self.ce_weight, self.logit_weight, self.feature_weight)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or self.ce_weight <= 0:
            raise ValueError("Loss weights must be finite/nonnegative; CE weight must be positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0 or self.epochs < 1:
            raise ValueError("Temperature and epochs must be positive")
        if self.batch_size != 32 or self.learning_rate != .001 or self.weight_decay != .0001:
            raise ValueError("This paired extension fixes B32 and AdamW(lr=.001, wd=.0001)")
        if not self.selection_epochs or tuple(sorted(set(self.selection_epochs))) != self.selection_epochs:
            raise ValueError("selection_epochs must be nonempty, unique and increasing")
        if min(self.selection_epochs) < 1 or max(self.selection_epochs) > self.epochs:
            raise ValueError("selection_epochs must lie within the training budget")
        if self.kd_until_epoch is not None and not 1 <= self.kd_until_epoch <= self.epochs:
            raise ValueError("kd_until_epoch must lie within the training budget")

    def kd_active(self, epoch):
        return self.kd_until_epoch is None or epoch <= self.kd_until_epoch


def training_projection(seed, device="cpu"):
    """32 -> 512, no bias; neither construction nor initialization changes global RNG."""
    with torch.random.fork_rng(devices=[]):
        projection = nn.Linear(32, 512, bias=False)
        generator = torch.Generator(device="cpu").manual_seed(seed + 1000000)
        with torch.no_grad():
            projection.weight.uniform_(-1 / math.sqrt(32), 1 / math.sqrt(32), generator=generator)
    return projection.to(device)


def loss_terms(logits, labels, config, epoch, teacher_logits=None,
               student_features=None, teacher_features=None, projection=None):
    """Explicit CE + forward KL (teacher || student) + single-layer cosine loss."""
    logits = logits.float()
    ce = F.cross_entropy(logits, labels)
    logit_kd = ce.new_zeros(())
    feature_kd = ce.new_zeros(())
    if config.kd_active(epoch) and config.logit_weight:
        if teacher_logits is None:
            raise ValueError("An active logit loss requires aligned teacher logits")
        temperature = config.temperature
        target = F.softmax(teacher_logits.detach().float() / temperature, dim=1)
        logit_kd = temperature ** 2 * F.kl_div(
            F.log_softmax(logits / temperature, dim=1), target, reduction="batchmean")
    if config.kd_active(epoch) and config.feature_weight:
        if student_features is None or teacher_features is None or projection is None:
            raise ValueError("An active feature loss requires both features and a projection")
        projected = projection(student_features.float())
        feature_kd = (1 - F.cosine_similarity(
            projected, teacher_features.detach().float(), dim=1, eps=1e-8)).mean()
    # CE coefficient stays fixed when KD stops: the schedule does not silently rescale CE.
    total = config.ce_weight * ce + config.logit_weight * logit_kd + config.feature_weight * feature_kd
    return total, {"ce": ce, "logit_kd_t2": logit_kd, "feature_kd": feature_kd}


def _autocast(device):
    device = torch.device(device)
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


@torch.inference_mode()
def predict(model, frames, batch_size=32):
    model.eval()
    with _autocast(next(model.parameters()).device):
        return torch.cat([model(batch).float().cpu() for batch in frames.split(batch_size)])


@torch.inference_mode()
def refresh_bn(model, frames):
    """CPU/CUDA adaptation of grouped_v2/stopping.py's train-only layerwise moments."""
    model.eval()
    layers = list(model.features)
    for index, layer in enumerate(layers):
        if not isinstance(layer, nn.BatchNorm3d):
            continue
        total = torch.zeros_like(layer.running_mean, dtype=torch.float64)
        squares = torch.zeros_like(total)
        count = 0
        for images in frames.split(32):
            for view in (images, images.flip([3])):
                z = view.permute(0, 4, 1, 2, 3).float().mul_(1 / 127.5).sub_(1)
                with _autocast(frames.device):
                    for operation in layers[:index]:
                        z = operation(z)
                z = z.float()
                total += z.sum((0, 2, 3, 4)).double()
                squares += z.square().sum((0, 2, 3, 4)).double()
                count += z.numel() // z.shape[1]
        mean = total / count
        layer.running_mean.copy_(mean)
        layer.running_var.copy_((squares / count - mean.square()).clamp_min(0))
    return model


def metrics(logits, labels):
    labels = labels.cpu()
    confusion = torch.bincount(2 * labels + logits.argmax(1), minlength=4).reshape(2, 2)
    f1 = 2. * confusion.diag().double() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    probabilities = logits.double().softmax(1)[:, 1].numpy()
    ranks = pd.Series(probabilities).rank(method="average").to_numpy()
    positives = labels.numpy() == 1
    npos, nneg = positives.sum(), (~positives).sum()
    auc = float((ranks[positives].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return {"val_f1": f1.mean().item(), "val_nll": F.cross_entropy(logits, labels).item(),
            "val_auc": auc, "val_accuracy": confusion.diag().sum().item() / len(labels)}


def _tensor_hash(tensor):
    if tensor is None:
        return None
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _json_write(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def fit(repo, output, seed, train_x, train_y, val_x, val_y, targets=None, *,
        config=None, teacher_features=None, device="cpu", val_rows=None, provenance=None):
    """Train one fold/seed/config; inputs are the original uint8 clip tensors.

    targets: N x 2(raw/flip) x 2(classes); teacher_features: N x 2 x 512.
    best.pt/last.pt/epoch_*.pt are bare canonical student state dicts. Projection
    parameters live in separate files and never alter student inference.
    """
    config = config or FitConfig()
    config.validate()
    repo, output, device = Path(repo).resolve(), Path(output).resolve(), torch.device(device)
    reference = reference_module(repo)
    for name, x, y in (("train", train_x, train_y), ("val", val_x, val_y)):
        if x.dtype != torch.uint8 or tuple(x.shape[1:]) != (8, 64, 64, 3) or len(x) != len(y):
            raise ValueError(f"Invalid {name} shape or dtype")
        if y.dtype != torch.int64 or set(y.cpu().tolist()) != {0, 1}:
            raise ValueError(f"{name} labels must be int64 and contain both binary classes")
    for name, value, shape, required in (
        ("targets", targets, (len(train_y), 2, 2), config.logit_weight > 0),
        ("teacher_features", teacher_features, (len(train_y), 2, 512), config.feature_weight > 0),
    ):
        if required and value is None:
            raise ValueError(f"{name} is required by the configured loss")
        if value is not None and (tuple(value.shape) != shape or not torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite with shape {shape}")
    if teacher_features is not None and not (teacher_features.norm(dim=-1) > 0).all():
        raise ValueError("Teacher feature directions must be nonzero")
    if val_rows is not None and (len(val_rows) != len(val_y) or
        not np.array_equal(val_rows.label.to_numpy(), val_y.cpu().numpy())):
        raise ValueError("Validation metadata must exactly match tensor row order")

    identity = {"config": asdict(config), "seed": int(seed), "repo": str(repo),
                "device": str(device), "torch_version": str(torch.__version__),
                "threads": torch.get_num_threads(), "student_parameters": STUDENT_PARAMETERS,
                "canonical_train_sha256": hashlib.sha256((repo / "experiments/video_kd_pilot/train.py").read_bytes()).hexdigest(),
                "extension_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs_sha256": {key: _tensor_hash(value) for key, value in {
                    "train_x": train_x, "train_y": train_y, "val_x": val_x, "val_y": val_y,
                    "teacher_logits": targets, "teacher_features": teacher_features}.items()},
                "provenance": provenance or {}}
    identity = json.loads(json.dumps(identity))  # Canonical JSON list/tuple representation.
    output.mkdir(parents=True, exist_ok=True)
    configuration_file = output / "config.json"
    if configuration_file.exists():
        if json.loads(configuration_file.read_text()) != identity:
            raise ValueError(f"Refusing to reuse output with a different configuration/targets: {output}")
        if (output / "done.json").exists():
            required = ["best.pt", "last.pt", "curves.csv", "development.csv", "validation_predictions.csv.gz"]
            required += [f"epoch_{epoch}.pt" for epoch in config.selection_epochs]
            if not all((output / name).is_file() for name in required):
                raise ValueError("Completed run is missing a required artifact")
            return json.loads((output / "done.json").read_text())
    elif any(output.iterdir()):
        raise ValueError(f"Refusing to write into a nonempty unrecognized output directory: {output}")
    else:
        _json_write(configuration_file, identity)

    reference.seed_all(seed)
    model = reference.Model(8).to(device=device, memory_format=torch.channels_last_3d)
    if sum(parameter.numel() for parameter in model.parameters()) != STUDENT_PARAMETERS:
        raise ValueError("Canonical fixed student architecture changed")
    initial_state_hash = _state_hash(model.state_dict())
    projection = training_projection(seed, device) if config.feature_weight else None
    captured = []
    handle = model.head.register_forward_pre_hook(lambda layer, args: captured.append(args[0])) if projection else None
    parameters = list(model.parameters()) + (list(projection.parameters()) if projection else [])
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    train_x, val_x = train_x.to(device), val_x.to(device)
    target_y = train_y.to(device)
    targets = targets.detach().float().to(device) if targets is not None else None
    teacher_features = teacher_features.detach().float().to(device) if teacher_features is not None else None
    batch_rng = np.random.default_rng(seed + 10000)
    order_digest = hashlib.sha256()
    rows, developments, predictions = [], [], []
    best = None
    start = time.monotonic()
    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            order_np = batch_rng.permutation(len(train_y))
            flip_np = batch_rng.random(len(train_y)) < .5
            order_digest.update(order_np.tobytes())
            order_digest.update(flip_np.tobytes())
            order = torch.from_numpy(order_np).to(device)
            flip = torch.from_numpy(flip_np).to(device)
            totals = {"loss": 0., "ce": 0., "logit_kd_t2": 0., "feature_kd": 0.}
            for indices in order.split(config.batch_size):
                images, use_flip = train_x[indices], flip[indices]
                images = torch.where(use_flip[:, None, None, None, None], images.flip([3]), images)
                hints = targets[indices, use_flip.long()] if targets is not None else None
                hints_features = teacher_features[indices, use_flip.long()] if teacher_features is not None else None
                optimizer.zero_grad(set_to_none=True)
                captured.clear()
                with _autocast(device):
                    logits = model(images)
                loss, terms = loss_terms(logits, target_y[indices], config, epoch, hints,
                    captured[-1] if projection else None, hints_features, projection)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                for key, value in {"loss": loss, **terms}.items():
                    totals[key] += value.detach().item() * len(indices)
            row = {"epoch": epoch, "kd_active": config.kd_active(epoch),
                   **{key: value / len(train_y) for key, value in totals.items()}}
            if config.train_metrics:
                row.update({"train_" + key.removeprefix("val_"): value
                            for key, value in metrics(predict(model, train_x), train_y).items()})
            if epoch in config.selection_epochs:
                torch.save(model.state_dict(), output / f"epoch_{epoch}.pt")
                # Recalibration is performed on an isolated copy. Its BN moments never
                # influence the continuing optimization trajectory.
                evaluation_model = copy.deepcopy(model) if config.refresh_bn else model
                if config.refresh_bn:
                    refresh_bn(evaluation_model, train_x)
                logits_val = predict(evaluation_model, val_x)
                scores = metrics(logits_val, val_y)
                development = {"epoch": epoch, "refresh_bn": config.refresh_bn, **scores}
                developments.append(development)
                row.update(scores)
                if val_rows is None:
                    part = pd.DataFrame({"sample_index": np.arange(len(val_y)), "label": val_y.cpu().numpy()})
                else:
                    part = val_rows.copy().reset_index(drop=True)
                part = part.assign(epoch=epoch, seed=seed,
                    p=logits_val.double().softmax(1)[:, 1].numpy(),
                    logit0=logits_val[:, 0].numpy(), logit1=logits_val[:, 1].numpy())
                predictions.append(part)
                key = (scores["val_f1"], -scores["val_nll"], -epoch)
                if best is None or key > best:
                    best = key
                    torch.save(evaluation_model.state_dict(), output / "best.pt")
                    if projection:
                        torch.save(projection.state_dict(), output / "best_projection.pt")
                del evaluation_model
                pd.DataFrame(developments).to_csv(output / "development.csv", index=False)
                pd.concat(predictions, ignore_index=True).to_csv(output / "validation_predictions.csv.gz", index=False)
                print(json.dumps({"output": str(output), **development}), flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(output / "curves.csv", index=False)
            _json_write(output / "status.json", {"epoch": epoch, "epochs": config.epochs,
                "seconds": time.monotonic() - start, "batch_stream_sha256": order_digest.hexdigest()})
        torch.save(model.state_dict(), output / "last.pt")
        if projection:
            torch.save(projection.state_dict(), output / "last_projection.pt")
        result = {"seed": seed, "width": 8, "epochs": config.epochs,
                  "parameters": STUDENT_PARAMETERS, "projection_parameters": 16384 if projection else 0,
                  "selected_epoch": -best[2], "val_f1": best[0], "val_nll": -best[1],
                  "selection_rule": "highest macro F1, then lowest NLL, then earliest predefined epoch",
                  "selection_refresh_bn": config.refresh_bn,
                  "initial_state_sha256": initial_state_hash,
                  "batch_stream_sha256": order_digest.hexdigest(),
                  "seconds": time.monotonic() - start, "train_clips": len(train_y), "val_clips": len(val_y),
                  "device": str(device), "pytorch": str(torch.__version__), "threads": torch.get_num_threads(),
                  "bf16": device.type == "cuda" and torch.cuda.is_bf16_supported()}
        _json_write(output / "done.json", result)
        return result
    finally:
        if handle:
            handle.remove()
        captured.clear()


def load_development_data(repo, pixels, fold, *, need_logits=True, teacher_logits_path=None,
                          need_features=False, teacher_features_path=None):
    """Read only fold>=0 pixels via their original manifest index (full 2000-row cache)."""
    repo = Path(repo).resolve()
    pilot = repo / "experiments/video_kd_pilot"
    manifest = pd.read_csv(pilot / "grouped_v2/manifest.csv")
    development = manifest.loc[manifest.dataset.eq("rlvs_full") & manifest.fold.ge(0)].copy()
    if fold not in {0, 1, 2, 3} or len(development) != 924:
        raise ValueError("Expected the frozen 924-clip, four-fold RLVS development manifest")
    if not development["clip"].is_unique or not development["index"].is_unique:
        raise ValueError("Development clip identities/indices must be unique")
    if not development.groupby("group").fold.nunique().eq(1).all():
        raise ValueError("A material group spans folds")
    train_rows = development.loc[development.fold.ne(fold)].copy()
    val_rows = development.loc[development.fold.eq(fold)].copy()
    if not set(train_rows.group).isdisjoint(val_rows.group):
        raise ValueError("Train/validation groups overlap")
    cache = np.load(pixels, mmap_mode="r", allow_pickle=False)
    if cache.shape != (2000, 8, 64, 64, 3) or cache.dtype != np.uint8:
        raise ValueError("Expected uint8 cache with shape (2000,8,64,64,3) and original indices")
    arrays = []
    for part in (train_rows, val_rows):
        if not part.fold.ge(0).all():
            raise ValueError("Pixel loading is restricted to development rows")
        selected = cache[part["index"].to_numpy(dtype=np.int64)]
        if not selected.reshape(len(selected), -1).any(axis=1).all():
            raise ValueError("A selected development clip is zero/unpopulated; finish decoding before training")
        arrays.extend([torch.from_numpy(selected), torch.tensor(part.label.to_numpy(), dtype=torch.int64)])
    targets, features = None, None
    if need_logits:
        path = Path(teacher_logits_path) if teacher_logits_path else pilot / "pretrained_teacher/teacher_logits.csv.gz"
        teacher = pd.read_csv(path)
        rows = teacher.loc[teacher.fold.eq(fold)].set_index("clip", verify_integrity=True).loc[train_rows["clip"]]
        if not np.array_equal(rows.clip_fold.to_numpy(), train_rows.fold.to_numpy()) or not np.array_equal(rows.label.to_numpy(), train_rows.label.to_numpy()):
            raise ValueError("Teacher target rows/folds/labels do not match the training clips")
        if not (rows.clip_fold.ge(0) & rows.clip_fold.ne(fold)).all():
            raise ValueError("Teacher targets include non-training clips")
        margins = torch.tensor(rows[["raw", "flip"]].to_numpy(), dtype=torch.float32)
        targets = torch.stack([-margins / 2, margins / 2], dim=-1)
    if need_features:
        path = Path(teacher_features_path) if teacher_features_path else pilot / "pretrained_teacher/features.npz"
        with np.load(path, allow_pickle=False) as data:
            ids = pd.Index(data["clips"])
            indexer = ids.get_indexer(train_rows["clip"])
            if not ids.is_unique or (indexer < 0).any():
                raise ValueError("Teacher features lack unique aligned training clip IDs")
            features = torch.tensor(data["x"][indexer], dtype=torch.float32)
    return train_rows, val_rows, arrays, targets, features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--pixels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fold", required=True, type=int, choices=range(4))
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--selection-epochs", nargs="+", type=int, default=list(GRID))
    parser.add_argument("--lambda-kd", type=float, default=.5,
                        help="Original convex logit KD: (1-lambda)*CE + lambda*T^2*KL")
    parser.add_argument("--temperature", type=float, default=2.)
    parser.add_argument("--ce-weight", type=float)
    parser.add_argument("--logit-weight", type=float)
    parser.add_argument("--feature-weight", type=float, default=0.)
    parser.add_argument("--kd-until-epoch", type=int)
    parser.add_argument("--teacher-logits", type=Path)
    parser.add_argument("--teacher-features", type=Path)
    parser.add_argument("--no-refresh-bn", action="store_true")
    parser.add_argument("--train-metrics", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.lambda_kd < 1 or args.threads < 1:
        parser.error("--lambda-kd must be in [0,1); --threads must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(args.threads)
    config = FitConfig(epochs=args.epochs, temperature=args.temperature,
        ce_weight=1 - args.lambda_kd if args.ce_weight is None else args.ce_weight,
        logit_weight=args.lambda_kd if args.logit_weight is None else args.logit_weight,
        feature_weight=args.feature_weight, kd_until_epoch=args.kd_until_epoch,
        selection_epochs=tuple(args.selection_epochs), refresh_bn=not args.no_refresh_bn,
        train_metrics=args.train_metrics)
    config.validate()
    train_rows, val_rows, arrays, targets, features = load_development_data(
        args.repo, args.pixels, args.fold, need_logits=config.logit_weight > 0,
        teacher_logits_path=args.teacher_logits, need_features=config.feature_weight > 0,
        teacher_features_path=args.teacher_features)
    membership = pd.concat([train_rows.assign(role="train"), val_rows.assign(role="val")])
    provenance = {"fold": args.fold, "pixels": str(args.pixels.resolve()),
        "membership_sha256": hashlib.sha256(membership[["clip", "index", "label", "group", "fold", "role"]].to_csv(index=False).encode()).hexdigest(),
        "teacher_logits_path": str((args.teacher_logits or args.repo / "experiments/video_kd_pilot/pretrained_teacher/teacher_logits.csv.gz").resolve()) if targets is not None else None,
        "teacher_features_path": str((args.teacher_features or args.repo / "experiments/video_kd_pilot/pretrained_teacher/features.npz").resolve()) if features is not None else None,
        "held_out_pixels_read": False, "input_matching_performed": False}
    result = fit(args.repo, args.output, args.seed, *arrays, targets, config=config,
        teacher_features=features, device=args.device,
        val_rows=val_rows[["clip", "index", "label", "group", "fold"]], provenance=provenance)
    membership[["clip", "index", "label", "group", "fold", "role"]].to_csv(args.output / "membership.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
