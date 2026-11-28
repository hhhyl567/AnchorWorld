"""Training-free decode fusion: keep each voxel's most central window, blend a seam band.

The GS decoder is reliable near a 64³ window center (APE / Swin see an object
interior) and unreliable at local 0 or 63. Overlapping windows are decoded in
local coordinates; each occupied voxel takes a softmax over the covering
windows whose planar centers are within ``band`` of the nearest center.
Interior voxels collapse to a single window. Only the seam band mixes
attributes, and each (voxel, gaussian index) is emitted once.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from core.anchorworld.window_grid import WindowSpec


def center_keep_weights(
    xyz: np.ndarray,
    windows: Sequence[WindowSpec],
    *,
    band: float = 16.0,
    temp: float | None = None,
) -> np.ndarray:
    """Blend weights ``[N, W]`` for occupied voxels.

    ``xyz`` is world voxel coordinates ``[N, 3]``. Distance is planar (x, y)
    to ``WindowSpec.center``. A window that does not contain the voxel gets
    weight 0. ``band`` is the maximum extra distance (voxels) from the nearest
    covering center that still receives mass; along a straight seam the
    geometric half-width is about ``band / 2``.
    """
    if band <= 0:
        raise ValueError("band must be > 0")
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must be [N,3], got {pts.shape}")
    n = pts.shape[0]
    wcount = len(windows)
    if wcount == 0:
        raise ValueError("windows must be non-empty")
    temperature = float(band / 3.0 if temp is None else temp)
    if temperature <= 0:
        raise ValueError("temp must be > 0")

    origins = np.array([win.origin for win in windows], dtype=np.float64)
    ends = np.array([win.end for win in windows], dtype=np.float64)
    centers = np.array([win.center for win in windows], dtype=np.float64)

    # [N, W]
    inside = np.ones((n, wcount), dtype=bool)
    for axis in range(3):
        inside &= pts[:, axis : axis + 1] >= origins[None, :, axis]
        inside &= pts[:, axis : axis + 1] < ends[None, :, axis]

    dx = pts[:, None, 0] - centers[None, :, 0]
    dy = pts[:, None, 1] - centers[None, :, 1]
    dist = np.sqrt(dx * dx + dy * dy)
    dist = np.where(inside, dist, np.inf)

    nearest = np.min(dist, axis=1, keepdims=True)
    if not np.isfinite(nearest).all():
        raise ValueError("voxel is not covered by any window")
    delta = dist - nearest
    logits = -delta / temperature
    logits = np.where(inside & (delta <= band) & np.isfinite(dist), logits, -np.inf)

    m = np.max(logits, axis=1, keepdims=True)
    # rows are finite: the nearest window has delta 0 and logit 0
    exp = np.exp(logits - m)
    exp = np.where(np.isfinite(logits), exp, 0.0)
    denom = exp.sum(axis=1, keepdims=True)
    return (exp / np.maximum(denom, 1e-12)).astype(np.float64)
