"""Opt-in radial calibration of fused text conditions (not an OT solver).

Restore each token's L2 norm to the spatially weighted RMS of original
same-index token norms. Preserve fused directions; no semantic guarantee.
"""
import torch


def restore_condition_norm(fused, anchors, weights):
    if anchors.ndim == 4 and anchors.shape[1] == 1:
        anchors = anchors[:, 0]
    if fused.ndim != 3 or fused.shape[0] != 1 or anchors.ndim != 3:
        raise ValueError('expected fused [1,T,D], anchors [K,T,D]')
    if fused.shape[1:] != anchors.shape[1:]:
        raise ValueError('condition shapes differ')
    w = torch.as_tensor(weights, device=fused.device, dtype=torch.float32)
    if w.shape != (anchors.shape[0],) or not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('invalid condition weights')
    w = w / w.sum()
    a = anchors.to(device=fused.device, dtype=torch.float32)
    target = (a.square().sum(-1) * w[:, None]).sum(0).sqrt()
    x = fused.float()
    norm = x.norm(dim=-1)
    # Zero vectors have no direction to restore; leave them zero.
    gain = torch.where(norm > 1e-8, target[None] / norm.clamp_min(1e-8), torch.ones_like(norm))
    return (x * gain[..., None]).to(fused.dtype)
