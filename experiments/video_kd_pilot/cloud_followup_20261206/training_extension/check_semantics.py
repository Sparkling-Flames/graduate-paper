"""Small loss/RNG/architecture contract checks, NOT accuracy or performance experiments."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from fixed_student_kd import (
    FitConfig, STUDENT_PARAMETERS, _state_hash, loss_terms, reference_module,
    training_projection,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    reference = reference_module(args.repo)
    checks = []

    # Compare against the actual original loss, with exactly the original T=2, lambda=.5.
    logits = torch.tensor([[.6, -.2], [-.3, 1.1], [.9, .1]], requires_grad=True)
    labels = torch.tensor([0, 1, 1])
    hints = torch.tensor([[1.2, -1.2], [-.8, .8], [-1.5, 1.5]], requires_grad=True)
    cfg = FitConfig()
    old = reference.loss_terms(logits, labels, "kd_ce", hints)[0]
    new, _ = loss_terms(logits, labels, cfg, 1, hints)
    torch.testing.assert_close(new, old, rtol=0, atol=0)
    old_gradient = torch.autograd.grad(old, logits, retain_graph=True)[0]
    new_gradient = torch.autograd.grad(new, logits)[0]
    torch.testing.assert_close(new_gradient, old_gradient, rtol=0, atol=0)
    assert hints.grad is None
    checks.append("T2_lambda0.5_loss_and_student_gradient_equal_original")

    # Explicitly check the forward direction of KL and its T^2 factor.
    q = (hints.detach() / cfg.temperature).softmax(1)
    p = (logits.detach() / cfg.temperature).softmax(1)
    expected_kl = (q * (q.log() - p.log())).sum(1).mean() * cfg.temperature ** 2
    _, terms = loss_terms(logits, labels, cfg, 1, hints)
    torch.testing.assert_close(terms["logit_kd_t2"], expected_kl, rtol=1e-5, atol=1e-7)
    checks.append("forward_teacher_to_student_KL_and_T_squared")

    # Canonical model initialization is untouched; the auxiliary projection has a separate RNG.
    reference.seed_all(20261121)
    model = reference.Model(8).to(memory_format=torch.channels_last_3d)
    initial = _state_hash(model.state_dict())
    rng_before = torch.get_rng_state().clone()
    projection = training_projection(20261121)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) == STUDENT_PARAMETERS
    assert sum(p.numel() for p in projection.parameters()) == 16384
    assert not any("projection" in key for key in model.state_dict())
    reference.seed_all(20261121)
    twin = reference.Model(8).to(memory_format=torch.channels_last_3d)
    assert initial == _state_hash(twin.state_dict())
    twin.load_state_dict(model.state_dict(), strict=True)
    checks.append("canonical_19258_parameter_model_and_paired_initialization_preserved")
    checks.append("projection_does_not_change_global_rng_or_student_checkpoint_schema")

    # These are fixed algebra tensors, not synthetic RGB data or an efficacy experiment.
    student_features = (torch.arange(96, dtype=torch.float32).reshape(3, 32) / 96 + .01).requires_grad_()
    teacher_features = (torch.arange(1536, dtype=torch.float32).reshape(3, 512) / 1536 + .02).requires_grad_()
    feature_cfg = replace(cfg, ce_weight=1., logit_weight=0., feature_weight=.25)
    loss, _ = loss_terms(logits, labels, feature_cfg, 1,
        student_features=student_features, teacher_features=teacher_features, projection=projection)
    loss.backward()
    assert teacher_features.grad is None
    assert student_features.grad is not None and student_features.grad.abs().sum() > 0
    assert projection.weight.grad is not None and projection.weight.grad.abs().sum() > 0
    assert _state_hash(model.state_dict()) == initial
    checks.append("feature_loss_reaches_student_and_projection_but_detaches_teacher")

    stopped_cfg = replace(cfg, kd_until_epoch=10)
    assert stopped_cfg.kd_active(10) and not stopped_cfg.kd_active(11)
    stopped, terms = loss_terms(logits, labels, stopped_cfg, 11)
    torch.testing.assert_close(stopped, cfg.ce_weight * F.cross_entropy(logits, labels), rtol=0, atol=0)
    assert terms["logit_kd_t2"].item() == terms["feature_kd"].item() == 0
    checks.append("KD_stop_is_inclusive_and_preserves_declared_CE_coefficient")
    print(json.dumps({"status": "passed", "checks": checks,
                      "performance_claim": False, "initial_state_sha256": initial}, indent=2))


if __name__ == "__main__":
    main()
