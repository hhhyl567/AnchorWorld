"""Detached dark underside sheets are removed; continuous dark volumes stay."""

import numpy as np

from core.anchorworld.decode_logit_blend import drop_detached_underside


def _pts(n, x, z, y, luma):
    return (
        np.full(n, y) + np.linspace(-0.004, 0.004, n),
        np.full(n, x),
        np.full(n, z),
        np.full(n, luma),
    )


def test_drops_gapped_dark_sheet():
    chunks = [
        _pts(200, 0.1, -0.1, -0.10, 0.08),  # dark sheet
        _pts(800, 0.1, -0.1, -0.03, 0.55),  # main ground
    ]
    y, x, z, lum = [np.concatenate(t) for t in zip(*chunks)]
    keep, info = drop_detached_underside(
        y, x, z, lum, grid_w=1, grid_h=1, stride=1.0, bins=30, skip_corners=False
    )
    assert info["dropped"] > 100
    assert keep.sum() < len(keep)
    assert keep[y > -0.06].all()
    assert not keep[y < -0.08].any()


def test_keeps_continuous_dark_volume():
    y = np.linspace(-0.08, 0.04, 600)
    x = np.zeros_like(y)
    z = np.zeros_like(y)
    lum = np.full_like(y, 0.05)
    keep, info = drop_detached_underside(
        y, x, z, lum, grid_w=1, grid_h=1, stride=1.0, bins=30
    )
    assert info["dropped"] == 0
    assert keep.all()


def test_corner_skip_is_optional():
    n = 400
    y_low = np.full(n, -0.10) + np.linspace(-0.004, 0.004, n)
    y_hi = np.full(n * 4, -0.03) + np.linspace(-0.004, 0.004, n * 4)
    y = np.concatenate([y_low, y_hi])
    x = np.concatenate([np.full(n, 0.1), np.full(n * 4, 0.1)])
    z = np.concatenate([np.full(n, -0.1), np.full(n * 4, -0.1)])
    lum = np.concatenate([np.full(n, 0.08), np.full(n * 4, 0.55)])
    keep, info = drop_detached_underside(
        y, x, z, lum, grid_w=2, grid_h=2, stride=1.0, bins=30
    )
    assert info["dropped"] > 0
    keep2, info2 = drop_detached_underside(
        y, x, z, lum, grid_w=2, grid_h=2, stride=1.0, bins=30, skip_corners=True
    )
    assert info2["dropped"] == 0
    assert keep2.all()
