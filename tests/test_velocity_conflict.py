"""Conflict-aware velocity fusion should not collapse to one-hot at modest strength."""

from __future__ import annotations

import torch

from core.anchorworld.world_multidiffusion import (
    conflict_active_at_t,
    conflict_aware_weights,
    fuse_anchor_velocities,
)


def test_identical_velocities_keep_weights():
    w = torch.tensor([[0.6, 0.3, 0.1], [0.25, 0.5, 0.25]], dtype=torch.float64)
    v0 = torch.ones(2, 4, dtype=torch.float64)
    vels = [v0, v0 + 0.0, v0 + 0.0]
    out = conflict_aware_weights(vels, w, strength=2.0, max_power=3.0)
    assert torch.allclose(out, w)


def test_conflict_sharpens_but_not_one_hot():
    w = torch.tensor([[0.55, 0.45]], dtype=torch.float64)
    v0 = torch.zeros(1, 8, dtype=torch.float64)
    v1 = torch.ones(1, 8, dtype=torch.float64)
    out = conflict_aware_weights([v0, v1], w, strength=2.0, max_power=3.0)
    assert torch.allclose(out.sum(dim=-1), torch.ones(1, dtype=torch.float64))
    assert float(out[0, 0]) > float(w[0, 0])
    assert float(out[0, 0]) < 0.92


def test_strength_zero_is_static_blend():
    w = torch.tensor([[[[0.7, 0.3]]]], dtype=torch.float32)
    v0 = torch.zeros(1, 2, 1, 1, 1)
    v1 = torch.ones(1, 2, 1, 1, 1)
    fused = fuse_anchor_velocities([v0, v1], w, conflict_cfg={"strength": 0.0}, t=0.1)
    expected = 0.7 * v0 + 0.3 * v1
    assert torch.allclose(fused, expected)


def test_late_gate():
    cfg = {"t_start": 0.3, "strength": 2.0}
    assert conflict_active_at_t(0.9, cfg) is False
    assert conflict_active_at_t(0.3, cfg) is True
    assert conflict_active_at_t(0.1, cfg) is True
    assert conflict_active_at_t(0.5, None) is False
