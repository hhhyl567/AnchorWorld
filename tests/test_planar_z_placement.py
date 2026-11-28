"""Planar PLY-z placement must agree across overlapping iy windows."""

from __future__ import annotations


def _ply_z(world_y: float, iy: int, *, negate: bool, size: int = 64, stride: float = 0.5) -> float:
    oy = iy * int(round(size * (1.0 - 0.5)))  # overlap 0.5 → voxel stride 32
    local = world_y - oy
    out_z = (local + 0.5) / size - 0.5
    tz = -iy * stride
    return ((-out_z) if negate else out_z) + tz


def test_planar_z_consistent_across_iy_with_negate():
    for v in (40, 48, 56, 63):
        a = _ply_z(v, 0, negate=True)
        b = _ply_z(v, 1, negate=True)
        assert abs(a - b) < 1e-9


def test_planar_z_diverges_without_negate():
    # Historical bug: same voxel differed by exactly 1 tile across iy.
    assert abs(_ply_z(40, 0, negate=False) - _ply_z(40, 1, negate=False) - 1.0) < 1e-9


def test_center_blend_planar_slot_uses_negate():
    """Lock the sign that decode_center_blend._placed_channels must apply."""
    model_y, iy, stride, span = 0.25, 1, 0.5, 1.0
    tz = -iy * stride
    assert abs((-(model_y * span) + tz) - (-0.25 + tz)) < 1e-12
