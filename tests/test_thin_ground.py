"""Tests for desert/snow ground-column thinning."""

from __future__ import annotations

import torch

from core.anchorworld.world_multidiffusion import thin_ground_columns


def test_thin_ground_keeps_city_drops_desert_sphere():
    # Two anchors at (0,0) city and (64,0) desert in planar voxel units.
    anchors = [[0.0, 0.0], [64.0, 0.0]]
    rows = []
    # City column at x=0: tall tower (z 0..40) — must survive (city weight ~1)
    for z in range(0, 41):
        rows.append([0, 0, 0, z])
    # Desert column: thick blob z=5..49 — keep near p15 ground band
    for z in range(5, 50):
        rows.append([0, 64, 0, z])
    coords = torch.tensor(rows, dtype=torch.int32)
    out = thin_ground_columns(
        coords,
        anchors,
        sigma_planar=20.0,
        thin_anchor_indices=[1],
        min_weight=0.4,
        max_span=16.0,
        keep_band=8,
        voxel_to_world=1.0,
    )
    xyz = out[:, 1:].numpy()
    city = xyz[xyz[:, 0] == 0]
    desert = xyz[xyz[:, 0] == 64]
    assert city[:, 2].max() >= 40
    assert desert[:, 2].max() - desert[:, 2].min() + 1 <= 8
    assert desert[:, 2].mean() < 25
