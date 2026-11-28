"""Unit tests for soft→hard blend schedule helpers."""

from __future__ import annotations

import torch

from core.anchorworld.world_multidiffusion import (
    blend_power_at_t,
    sharpen_anchor_weights,
)


def test_blend_power_soft_then_hard():
    sched = {"t_hard": 0.5, "p_max": 8.0}
    assert blend_power_at_t(0.9, sched) == 1.0
    assert blend_power_at_t(0.5, sched) == 1.0
    assert blend_power_at_t(0.49, sched) == 8.0
    assert blend_power_at_t(0.1, None) == 1.0


def test_sharpen_weights_argmax_as_p_grows():
    w = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]], dtype=torch.float64)
    soft = sharpen_anchor_weights(w, 1.0)
    assert torch.allclose(soft, w)
    hard = sharpen_anchor_weights(w, 16.0)
    assert torch.allclose(hard.sum(dim=-1), torch.ones(2, dtype=torch.float64))
    assert hard[0].argmax().item() == 0
    assert hard[1].argmax().item() == 1
    assert hard[0, 0] > 0.95
