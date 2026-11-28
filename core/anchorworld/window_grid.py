"""Overlapping cubic windows Ω_j for AnchorWorld Multidiffusion-style fusion.

Each window is a 64³ cube; adjacent windows overlap by half (stride = size/2).
World coordinates are in voxel units along (x, y, z). TRELLIS-text sparse
structure is **z-up**: the ground plane spans voxel axes (x, y) and the
vertical axis is z. The 2D window lattice tiles (x, y) while z is fixed at
the window size. The Gaussian decoder swaps voxel (x, y, z) to PLY (x, z, y),
so fused PLY output is y-up with ground on (x, z) — see ``docs/anchorworld.md``.
``planar_axes`` (voxel space) defaults to (0, 1) meaning π(x)=(x,y).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    """One overlapping cube window."""

    index: int
    # Inclusive voxel origin of the window in world coords: (ox, oy, oz)
    origin: tuple[int, int, int]
    size: int
    # Continuous center in voxel units
    center: tuple[float, float, float]
    # Grid indices (ix, iy, iz) in the window lattice
    grid_index: tuple[int, int, int]

    @property
    def end(self) -> tuple[int, int, int]:
        o, s = self.origin, self.size
        return (o[0] + s, o[1] + s, o[2] + s)

    def contains(self, x: Sequence[float]) -> bool:
        o, e = self.origin, self.end
        return o[0] <= x[0] < e[0] and o[1] <= x[1] < e[1] and o[2] <= x[2] < e[2]

    def slices(self) -> tuple[slice, slice, slice]:
        o, e = self.origin, self.end
        return slice(o[0], e[0]), slice(o[1], e[1]), slice(o[2], e[2])


def _axis_starts(extent: int, size: int, stride: int) -> list[int]:
    if extent < size:
        return [0]
    starts = list(range(0, extent - size + 1, stride))
    last = extent - size
    if starts[-1] != last:
        starts.append(last)
    return starts


def build_overlapping_windows(
    world_size: tuple[int, int, int],
    window_size: int = 64,
    overlap_ratio: float = 0.5,
) -> list[WindowSpec]:
    """Build overlapping cubic windows covering ``world_size``.

    Args:
        world_size: (Sx, Sy, Sz) in voxels. For a single TRELLIS tile this is
            (64, 64, 64). The lattice tiles the voxel ground plane (x, y);
            z (vertical) stays at one layer. For an Nx×Ny planar tiling with
            half overlap, use e.g.
            ((N-1)*stride + 64, (M-1)*stride + 64, 64).
        window_size: cube edge length (paper: 64).
        overlap_ratio: fraction of overlapping voxels between adjacent
            windows (paper: half → 0.5 → stride = window_size // 2).

    Returns:
        Flat list of :class:`WindowSpec`, ordered by (iz, iy, ix).
    """
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0, 1)")
    stride = max(1, int(round(window_size * (1.0 - overlap_ratio))))

    sx, sy, sz = world_size
    xs = _axis_starts(sx, window_size, stride)
    ys = _axis_starts(sy, window_size, stride)
    zs = _axis_starts(sz, window_size, stride)

    windows: list[WindowSpec] = []
    idx = 0
    half = (window_size - 1) * 0.5
    for iz, oz in enumerate(zs):
        for iy, oy in enumerate(ys):
            for ix, ox in enumerate(xs):
                center = (ox + half, oy + half, oz + half)
                windows.append(
                    WindowSpec(
                        index=idx,
                        origin=(ox, oy, oz),
                        size=window_size,
                        center=center,
                        grid_index=(ix, iy, iz),
                    )
                )
                idx += 1
    return windows


def world_size_for_grid(
    grid_w: int,
    grid_h: int,
    window_size: int = 64,
    overlap_ratio: float = 0.5,
    height: int | None = None,
) -> tuple[int, int, int]:
    """Map a 2D tile/window lattice (W, H) to a 3D voxel world size.

    Windows are laid out on the voxel ground plane (x, y); voxel z is
    vertical (TRELLIS-text is z-up) and stays a single window layer.
    ``grid_w`` → x axis, ``grid_h`` → y axis, z = window height.

    The Gaussian decoder's PLY transform (model x,y,z → PLY x,-z,y) makes
    the final fused scene y-up; see ``docs/anchorworld.md``.
    """
    if grid_w < 1 or grid_h < 1:
        raise ValueError("grid dims must be >= 1")
    stride = max(1, int(round(window_size * (1.0 - overlap_ratio))))
    sx = (grid_w - 1) * stride + window_size
    sy = (grid_h - 1) * stride + window_size
    sz = height if height is not None else window_size
    return (sx, sy, sz)


def covering_windows(
    windows: Sequence[WindowSpec],
    point: Sequence[float],
) -> list[WindowSpec]:
    """Return A(x) = {j | x ∈ Ω_j}."""
    return [w for w in windows if w.contains(point)]


def window_centers_planar(
    windows: Sequence[WindowSpec],
    planar_axes: tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Nx2 array of planar centers π(c_j) (voxel ground plane x,y)."""
    ax0, ax1 = planar_axes
    return np.asarray(
        [[w.center[ax0], w.center[ax1]] for w in windows],
        dtype=np.float64,
    )
