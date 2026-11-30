"""Center channel log-scale residuals to remove a shared motion-strength offset."""
import torch


def relative_loss(channel_std, source_std):
    residual = channel_std.log() - source_std.log()
    return (residual - residual.median()).abs().mean()


def choose_batch(model, layer, x):
    from choose import G, features_by_scale
    losses = []
    with torch.inference_mode():
        for factor in [1, G]:
            v = x.clone()
            v[:, :3] *= factor
            means, squares, _, _ = features_by_scale(model, layer, v)
            std = ((squares.mean(0) - means.mean(0).square()).clamp_min(0) + 1e-5).sqrt()
            losses.append(relative_loss(std, (layer.running_var + 1e-5).sqrt()).item())
    return (1 if losses[0] <= losses[1] else G), losses
