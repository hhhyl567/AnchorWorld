"""Tests for SS-time ground-plane keep mask / latent decay."""

from __future__ import annotations

import torch

from core.anchorworld.world_multidiffusion import (
    apply_ss_ground_plane,
    build_ss_ground_plane_mask,
)


def test_ground_plane_ceiling_constrains_desert_keeps_city():
    anchors = [[0.0, 0.0], [64.0, 0.0]]
    keep = build_ss_ground_plane_mask(
        (24, 16, 8),
        anchors,
        sigma_planar=20.0,
        flat_anchor_indices=[1],
        min_weight=0.4,
        z_hi=5,
        mode="ceiling",
        scale=4,
        voxel_to_world=1.0,
    )
    assert keep.shape == (1, 1, 24, 16, 8)
    desert_col = keep[0, 0, 16, 0]
    assert bool(desert_col[:5].all())
    assert not bool(desert_col[5:].any())
    city_col = keep[0, 0, 0, 0]
    assert bool(city_col.all())


def test_ground_plane_band_mode():
    anchors = [[0.0, 0.0], [64.0, 0.0]]
    keep = build_ss_ground_plane_mask(
        (24, 16, 8),
        anchors,
        sigma_planar=20.0,
        flat_anchor_indices=[1],
        min_weight=0.4,
        z_lo=2,
        z_hi=5,
        mode="band",
        scale=4,
        voxel_to_world=1.0,
    )
    desert_col = keep[0, 0, 16, 0]
    assert bool(desert_col[2]) and bool(desert_col[3]) and bool(desert_col[4])
    assert not bool(desert_col[0]) and not bool(desert_col[7])


def test_apply_zeros_out_of_band():
    z = torch.ones(1, 2, 4, 4, 8)
    keep = torch.ones(1, 1, 4, 4, 8, dtype=torch.bool)
    keep[..., 0:2] = False
    keep[..., 5:] = False
    out = apply_ss_ground_plane(z, keep, strength=1.0)
    assert float(out[..., 2:5].abs().sum()) > 0
    assert float(out[..., 0:2].abs().sum()) == 0.0
    assert float(out[..., 5:].abs().sum()) == 0.0
