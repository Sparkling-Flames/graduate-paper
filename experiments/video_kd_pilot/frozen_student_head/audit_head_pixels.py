"""Independent canonical-pixel replay and train-only coefficient audit.

This script does not import fit_heads, optimize a parameter, refresh BN, or read
internal/external holdout pixels. It verifies every archived refitted head.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


@torch.inference_mode()
def replay(model, pixels):
    logits = torch.cat([model(batch).cpu() for batch in pixels.split(32)]).double().numpy()
    return logits[:, 1] - logits[:, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--pixels', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    repo, root = args.repo.resolve(), args.root.resolve()
    out = root / 'audit'
    out.mkdir(parents=True, exist_ok=True)
    pilot = repo / 'experiments/video_kd_pilot'
    sys.path.insert(0, str(pilot / 'cloud_followup_20261206/training_extension'))
    from fixed_student_kd import reference_module
    canonical = reference_module(repo)
    torch.set_num_threads(args.threads)
    manifest = pd.read_csv(pilot / 'grouped_v2/manifest.csv')
    dev = manifest[manifest.dataset.eq('rlvs_full') & manifest.fold.ge(0)].copy()
    assert len(dev) == 924 and dev.group.nunique() == 80
    cache = np.load(args.pixels, mmap_mode='r', allow_pickle=False)
    summary, predictions, inner_signatures = [], [], {}
    started = time.monotonic()
    folders = sorted((root / 'heads').glob('fold*_seed*'))
    assert len(folders) == 48
    for folder in folders:
        done = read_json(folder / 'done.json')
        identity = done['identity']
        fold, seed, condition = [identity[k] for k in ('fold', 'seed', 'condition')]
        source = pilot / 'teacher_scale_control/fits' / folder.name / 'best.pt'
        assert sha(source) == identity['original_checkpoint_sha256']
        assert sha(root / 'fit_heads.py') == identity['script_sha256']
        feature_path = root / 'features' / folder.name / 'features.npz'
        assert sha(feature_path) == identity['features_sha256']
        with np.load(feature_path, allow_pickle=False) as f:
            feature = {k: f[k] for k in f.files}
        tr = dev[dev.fold.ne(fold)]
        va = dev[dev.fold.eq(fold)]
        np.testing.assert_array_equal(feature['train_indices'], tr['index'])
        np.testing.assert_array_equal(feature['val_indices'], va['index'])
        assert set(tr.group).isdisjoint(va.group)
        inner = pd.read_csv(folder / 'inner_splits.csv')
        pd.testing.assert_frame_equal(inner[['clip', 'index', 'label', 'group', 'fold']].reset_index(drop=True),
                                      tr[['clip', 'index', 'label', 'group', 'fold']].reset_index(drop=True))
        assert inner.groupby('group').inner_fold.nunique().eq(1).all()
        assert set(inner.inner_fold) == {0, 1, 2}
        signature = sha(folder / 'inner_splits.csv')
        assert inner_signatures.setdefault(fold, signature) == signature
        cv = pd.read_csv(folder / 'inner_cv.csv')
        assert len(cv) == 30 and cv.fit_success.all()
        expected = pd.read_csv(folder / 'predictions.csv.gz')
        original_state = torch.load(source, map_location='cpu', weights_only=True)
        original_logits = feature['val_logits_raw'].astype(np.float64)
        original_margin = original_logits[:, 1] - original_logits[:, 0]
        x = torch.from_numpy(cache[va['index'].to_numpy()])
        with np.load(folder / 'head_coefficients.npz', allow_pickle=False) as cf:
            coef = {k: cf[k] for k in cf.files}
        for method in ('linear32', 'margin_affine'):
            info = read_json(folder / f'{method}_fit.json')
            means = cv[cv.method.eq(method)].groupby('lambda_l2').validation_nll.mean()
            assert set(means.index) == {1e-4, 1e-3, 1e-2, .1, 1.}
            selected = max(means.index[means <= means.min() + 1e-12])
            assert selected == info['lambda_l2']
            if method == 'linear32':
                views = np.concatenate([feature['train_raw'], feature['train_flip']]).astype(np.float64)
            else:
                logits = np.concatenate([feature['train_logits_raw'], feature['train_logits_flip']]).astype(np.float64)
                views = (logits[:, 1] - logits[:, 0])[:, None]
            center = views.mean(0)
            scale = np.sqrt(((views - center) ** 2).mean(0))
            scale[scale == 0] = 1.
            np.testing.assert_allclose(coef[f'{method}_center'], center, atol=2e-13, rtol=2e-13)
            np.testing.assert_allclose(coef[f'{method}_scale'], scale, atol=2e-13, rtol=2e-13)
            raw_w = coef[f'{method}_standardized_coefficient'] / scale
            raw_b = coef[f'{method}_standardized_intercept'] - raw_w @ center
            np.testing.assert_allclose(coef[f'{method}_raw_coefficient'], raw_w, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(coef[f'{method}_raw_intercept'], raw_b, atol=2e-12, rtol=2e-12)
            # Recompute the final convex gradient from saved training inputs.
            standardized = (views - center) / scale
            scores = standardized @ coef[f'{method}_standardized_coefficient'] + coef[f'{method}_standardized_intercept']
            labels = np.tile(tr.label.to_numpy(), 2)
            residual = (expit(scores) - labels) / len(labels)
            gradient = np.r_[standardized.T @ residual + selected * coef[f'{method}_standardized_coefficient'], residual.sum()]
            if method == 'margin_affine' and coef[f'{method}_standardized_coefficient'][0] <= 1e-8 + 1e-12:
                gradient[0] = min(0., gradient[0])
            kkt = float(np.abs(gradient).max())
            assert kkt < 2e-5
            state = torch.load(folder / f'{method}.pt', map_location='cpu', weights_only=True)
            assert state.keys() == original_state.keys()
            non_head_keys = [k for k in state if not k.startswith('head.')]
            assert all(torch.equal(state[k], original_state[k]) for k in non_head_keys)
            model = canonical.Model(8).to(memory_format=torch.channels_last_3d)
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            parameters = sum(p.numel() for p in model.parameters())
            assert parameters == 19258
            pixel_margin = replay(model, x)
            assert all(torch.equal(model.state_dict()[k], original_state[k]) for k in non_head_keys)
            table = expected[expected.method.eq(method)].set_index('clip').loc[va['clip']]
            np.testing.assert_array_equal(table.label, va.label)
            deployment_error = float(np.max(np.abs(pixel_margin - table.deployment_margin.to_numpy())))
            assert deployment_error < 2e-5
            deployment_decisions = int(((pixel_margin > 0) != (table.deployment_margin.to_numpy() > 0)).sum())
            primary_decisions = int(((pixel_margin > 0) != (table.margin.to_numpy() > 0)).sum())
            assert deployment_decisions == primary_decisions == 0
            if method == 'margin_affine':
                assert info['raw_margin_slope'] > 0
                ideal = info['raw_margin_slope'] * original_margin + info['raw_margin_offset']
                np.testing.assert_allclose(ideal, table.margin, atol=2e-13, rtol=2e-13)
                assert roc_auc_score(va.label, ideal) == roc_auc_score(va.label, original_margin)
            summary.append(dict(fold=fold, seed=seed, condition=condition, method=method,
                validation_clips=len(va), parameters=parameters, checkpoint_sha256=sha(folder / f'{method}.pt'),
                unchanged_non_head_tensors=len(non_head_keys), backbone_and_bn_bitwise_unchanged=True,
                max_pixel_vs_saved_deployment_margin_error=deployment_error,
                max_pixel_vs_saved_primary_probability_error=float(np.max(np.abs(expit(pixel_margin) - table.p.to_numpy()))),
                deployment_decision_differences=deployment_decisions, primary_decision_differences=primary_decisions,
                selected_lambda_verified=True, training_standardization_verified=True, final_projected_gradient=kkt))
            predictions.append(va[['clip', 'index', 'label', 'group', 'fold']].copy().assign(
                seed=seed, condition=condition, method=method, pixel_margin=pixel_margin,
                pixel_p=expit(pixel_margin), saved_primary_margin=table.margin.to_numpy(),
                saved_deployment_margin=table.deployment_margin.to_numpy()))
        if len(summary) % 24 == 0:
            print(json.dumps({'audited_heads': len(summary), 'required': 96}), flush=True)
    checks = pd.DataFrame(summary)
    checks.to_csv(out / 'checkpoint_audit.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'pixel_replay.csv.gz', index=False)
    complete = dict(complete=True, audited_source_backbones=48, audited_new_heads=96,
        pixel_decisions=int(checks.validation_clips.sum()), all_backbone_and_bn_bitwise_unchanged=True,
        model_parameters=19258, primary_decision_differences=int(checks.primary_decision_differences.sum()),
        deployment_decision_differences=int(checks.deployment_decision_differences.sum()),
        maximum_pixel_vs_saved_deployment_margin_error=float(checks.max_pixel_vs_saved_deployment_margin_error.max()),
        maximum_pixel_vs_saved_primary_probability_error=float(checks.max_pixel_vs_saved_primary_probability_error.max()),
        maximum_recomputed_final_projected_gradient=float(checks.final_projected_gradient.max()),
        train_only_standardization_verified=96, inner_nll_penalty_selection_verified=96,
        shared_inner_membership_verified=True, read_heldout_or_external_pixels=False,
        canonical_model_sha256=sha(pilot / 'train.py'), audit_script_sha256=sha(__file__),
        torch=torch.__version__, threads=args.threads, seconds=time.monotonic()-started)
    (out / 'completion.json').write_text(json.dumps(complete, indent=2) + '\n')
    print(json.dumps(complete, indent=2), flush=True)


if __name__ == '__main__':
    main()
