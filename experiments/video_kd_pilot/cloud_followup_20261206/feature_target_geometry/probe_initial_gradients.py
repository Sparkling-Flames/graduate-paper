"""Two real training batches per fold: initial CE/feature gradient scale only.

No optimizer steps, validation inputs/scores, architecture changes, or efficacy claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training_extension"))
from fixed_student_kd import reference_module, training_projection, _state_hash


def norm(gradients, indices=None):
    selected = range(len(gradients)) if indices is None else indices
    return float(sum(g.double().square().sum().item() for i in selected if (g := gradients[i]) is not None) ** .5)


def cosine(a, b, indices):
    numerator = sum((a[i].double() * b[i].double()).sum().item()
                    for i in indices if a[i] is not None and b[i] is not None)
    return float(numerator / (norm(a, indices) * norm(b, indices)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    repo = args.repo.resolve()
    pilot = repo / "experiments/video_kd_pilot"
    manifest = pd.read_csv(pilot / "grouped_v2/manifest.csv")
    development = manifest.loc[manifest["dataset"].eq("rlvs_full") & manifest["fold"].ge(0)].copy()
    assert len(development) == 924
    with np.load(pilot / "pretrained_teacher/features.npz", allow_pickle=False) as cache:
        clips = pd.Index(cache["clips"])
        original_features = cache["x"]
    pixels = np.load(args.pixels, mmap_mode="r", allow_pickle=False)
    assert pixels.shape == (2000, 8, 64, 64, 3) and pixels.dtype == np.uint8
    reference = reference_module(repo)
    records, memberships, initial_hashes = [], [], []
    for fold in range(4):
        train = development.loc[development["fold"].ne(fold)].copy().reset_index(drop=True)
        assert (train["fold"].ge(0) & train["fold"].ne(fold)).all()
        positions = clips.get_indexer(train["clip"])
        assert (positions >= 0).all()
        features64 = original_features[positions].astype(np.float64)
        mean64 = features64.reshape(-1, 512).mean(0)
        raw_targets = torch.from_numpy(features64.astype(np.float32))
        centered_targets = torch.from_numpy((features64 - mean64).astype(np.float32))

        reference.seed_all(args.seed)
        model = reference.Model(8).to(device="cpu", memory_format=torch.channels_last_3d)
        model.train()
        initial_hashes.append(_state_hash(model.state_dict()))
        named_parameters = list(model.named_parameters())
        parameters = [p for _, p in named_parameters]
        backbone = [i for i, (name, _) in enumerate(named_parameters) if not name.startswith("head.")]
        original_parameters = [p.detach().clone() for p in parameters]
        projection = training_projection(args.seed, "cpu")
        captured = []
        handle = model.head.register_forward_pre_hook(lambda layer, values: captured.append(values[0]))
        rng = np.random.default_rng(args.seed + 10000)
        order = rng.permutation(len(train))
        flip = rng.random(len(train)) < .5
        try:
            for batch_number in range(2):
                indices = order[batch_number * 32:(batch_number + 1) * 32]
                chosen = train.iloc[indices]
                assert (chosen["fold"].ge(0) & chosen["fold"].ne(fold)).all()
                arrays = pixels[chosen["index"].to_numpy(dtype=np.int64)]
                assert arrays.reshape(len(arrays), -1).any(axis=1).all()
                images = torch.from_numpy(arrays)
                use_flip = torch.from_numpy(flip[indices])
                images = torch.where(use_flip[:, None, None, None, None], images.flip([3]), images)
                labels = torch.tensor(chosen["label"].to_numpy(), dtype=torch.long)
                captured.clear()
                logits = model(images)
                ce = F.cross_entropy(logits, labels)
                gradients_ce = torch.autograd.grad(ce, parameters, retain_graph=True, allow_unused=True)
                ce_norm = norm(gradients_ce)
                ce_backbone_norm = norm(gradients_ce, backbone)
                for target_name, targets in (("plain", raw_targets), ("train_mean_centered", centered_targets)):
                    target = targets[indices, use_flip.long()]
                    projected = projection(captured[-1])
                    feature_loss = (1 - F.cosine_similarity(projected, target.detach(), dim=1, eps=1e-8)).mean()
                    gradients_feature = torch.autograd.grad(feature_loss, parameters, retain_graph=True, allow_unused=True)
                    gradients_projection = torch.autograd.grad(feature_loss, list(projection.parameters()), retain_graph=True)
                    feature_norm = norm(gradients_feature)
                    feature_backbone_norm = norm(gradients_feature, backbone)
                    record = {
                        "fold": fold, "seed": args.seed, "batch": batch_number + 1,
                        "target": target_name, "clips": len(indices), "optimizer_steps": 0,
                        "ce_loss": float(ce.detach()), "feature_loss": float(feature_loss.detach()),
                        "ce_student_gradient_norm": ce_norm,
                        "ce_backbone_gradient_norm": ce_backbone_norm,
                        "feature_student_gradient_norm": feature_norm,
                        "feature_backbone_gradient_norm": feature_backbone_norm,
                        "feature_projection_gradient_norm": norm(gradients_projection),
                        "unweighted_student_gradient_ratio": feature_norm / ce_norm,
                        "unweighted_backbone_gradient_ratio": feature_backbone_norm / ce_backbone_norm,
                        "beta0p1_student_gradient_ratio": .1 * feature_norm / ce_norm,
                        "beta1p0_student_gradient_ratio": feature_norm / ce_norm,
                        "beta0p1_backbone_gradient_ratio": .1 * feature_backbone_norm / ce_backbone_norm,
                        "beta1p0_backbone_gradient_ratio": feature_backbone_norm / ce_backbone_norm,
                        "feature_ce_backbone_gradient_cosine": cosine(gradients_feature, gradients_ce, backbone),
                    }
                    records.append(record)
                memberships.append(chosen[["clip", "group", "fold", "label", "index"]].rename(columns={"fold": "clip_fold"}).assign(
                    analysis_fold=fold, batch=batch_number + 1, view=np.where(flip[indices], "flip", "raw")))
            assert all(torch.equal(before, after) for before, after in zip(original_parameters, parameters))
        finally:
            handle.remove()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(args.output / "initial_gradient_probe.csv", index=False)
    membership = pd.concat(memberships, ignore_index=True)
    membership.to_csv(args.output / "gradient_probe_membership.csv", index=False)
    summary = table.groupby("target").agg(
        batches=("batch", "size"),
        ce_gradient_mean=("ce_student_gradient_norm", "mean"),
        feature_gradient_mean=("feature_student_gradient_norm", "mean"),
        student_ratio_mean=("unweighted_student_gradient_ratio", "mean"),
        student_ratio_min=("unweighted_student_gradient_ratio", "min"),
        student_ratio_max=("unweighted_student_gradient_ratio", "max"),
        backbone_ratio_mean=("unweighted_backbone_gradient_ratio", "mean"),
        backbone_ratio_min=("unweighted_backbone_gradient_ratio", "min"),
        backbone_ratio_max=("unweighted_backbone_gradient_ratio", "max"),
        gradient_cosine_mean=("feature_ce_backbone_gradient_cosine", "mean"),
    ).reset_index()
    summary.to_csv(args.output / "initial_gradient_summary.csv", index=False)
    metadata = {
        "scope": "First two actual epoch-1 training batches in each development fold",
        "seed": args.seed, "batch_size": 32, "student_parameters": 19258,
        "projection": "The extension's bias-free Linear(32,512), seed+1000000, isolated RNG",
        "optimizer_steps": 0, "student_weights_unchanged": True,
        "batch_norm": "training mode; batch statistics; running buffers may update across the two batches",
        "gradient_ratio": "norm of gradient of batch-mean feature loss / norm of gradient of batch-mean CE",
        "backbone_gradient_ratio": "same ratio excluding the binary head, which has no feature-loss gradient",
        "centering": "Subtract fold training raw+flip mean in float64, then cast targets to float32",
        "initial_state_sha256_by_fold": initial_hashes,
        "membership_sha256": hashlib.sha256(membership.to_csv(index=False).encode()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "extension_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] / "training_extension/fixed_student_kd.py").read_bytes()).hexdigest(),
        "pytorch": str(torch.__version__), "threads": args.threads,
        "validation_or_heldout_pixels_or_metrics_read": False,
        "performance_claim": False,
        "limits": "Only initialization and two correlated batches; not the subsequent training trajectory or generalization",
    }
    (args.output / "gradient_probe_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
