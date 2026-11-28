"""Continuous planar-anchor Gaussian weights (AnchorWorld Eq.4).

For latent position x with planar projection π(x):
    g_k(x) = exp(-||π(x) - a_k||² / (2σ²))
    w_k(x) = g_k(x) / Σ_j g_j(x)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def anchor_gaussian_weights(
    planar_pos: Sequence[float] | np.ndarray,
    anchors: Sequence[Sequence[float]] | np.ndarray,
    sigma: float = 1.5,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute normalized Gaussian anchor weights at one planar position.

    Args:
        planar_pos: π(x) = (u, v)
        anchors: K×2 array of a_k
        sigma: spatial extent (world/planar units)
        eps: numerical floor

    Returns:
        w shape [K], sums to 1.
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    p = np.asarray(planar_pos, dtype=np.float64).reshape(2)
    a = np.asarray(anchors, dtype=np.float64).reshape(-1, 2)
    if a.shape[0] == 0:
        raise ValueError("need at least one anchor")
    d2 = np.sum((a - p[None, :]) ** 2, axis=1)
    g = np.exp(-d2 / (2.0 * sigma * sigma))
    s = float(g.sum())
    if s < eps:
        out = np.zeros_like(g)
        out[int(np.argmin(d2))] = 1.0
        return out
    return g / s


def planar_anchor_weight_field(
    planar_coords: np.ndarray,
    anchors: Sequence[Sequence[float]] | np.ndarray,
    sigma: float = 1.5,
) -> np.ndarray:
    """Batch-compute w_k(x) for many planar positions.

    Args:
        planar_coords: [N, 2] or [H, W, 2]
        anchors: K×2
        sigma: Gaussian scale

    Returns:
        weights with shape planar_coords.shape[:-1] + (K,)
    """
    coords = np.asarray(planar_coords, dtype=np.float64)
    a = np.asarray(anchors, dtype=np.float64).reshape(-1, 2)
    K = a.shape[0]
    leading = coords.shape[:-1]
    flat = coords.reshape(-1, 2)
    # [N, K]
    d2 = np.sum((flat[:, None, :] - a[None, :, :]) ** 2, axis=-1)
    g = np.exp(-d2 / (2.0 * sigma * sigma))
    s = g.sum(axis=1, keepdims=True)
    dead = s[:, 0] < 1e-12
    if np.any(dead):
        nn = np.argmin(d2[dead], axis=1)
        g[dead] = 0.0
        g[dead, nn] = 1.0
        s = g.sum(axis=1, keepdims=True)
    w = g / np.maximum(s, 1e-12)
    return w.reshape(*leading, K)


def window_center_weight_field(
    window,
    shape_leading: tuple[int, ...],
    anchors: Sequence[Sequence[float]],
    sigma: float,
    *,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Broadcast the same center weights used by window-condition OT.

    Diagnostic alternative to pointwise weighting; no token matching or RNG.
    """
    center = [window.center[axis] * voxel_to_world for axis in planar_axes]
    weights = anchor_gaussian_weights(center, anchors, sigma=sigma)
    return np.broadcast_to(weights, (*shape_leading, len(weights))).copy()


def anchor_index_for_window(
    window,
    anchor_ids: Sequence[str],
    anchor_grid_positions: dict[str, tuple[int, int]],
) -> int | None:
    """Return anchor index if ``window`` sits on an anchor lattice cell, else None.

    ``anchor_grid_positions`` maps anchor id → ``[grid_w, grid_h]`` from config;
    windows use ``grid_index=(ix, iy, iz)`` with the voxel ground plane on
    ``ix→x``, ``iy→y`` (iz is the single vertical layer, always 0).
    """
    ix, iy, _iz = window.grid_index
    for i, aid in enumerate(anchor_ids):
        pos = anchor_grid_positions.get(aid)
        if pos is None:
            continue
        ax, ay = int(pos[0]), int(pos[1])
        if ix == ax and iy == ay:
            return i
    return None


def one_hot_anchor_field(shape_leading: tuple[int, ...], K: int, anchor_idx: int) -> np.ndarray:
    """All-one-hot weight field ``[..., K]`` for a pure anchor window."""
    w = np.zeros((*shape_leading, K), dtype=np.float64)
    w[..., anchor_idx] = 1.0
    return w


def voxel_planar_coords(
    coords_xyz: np.ndarray,
    world_origin: Sequence[float] = (0.0, 0.0, 0.0),
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Map 3D voxel indices to planar world positions π(x).

    Args:
        coords_xyz: [N, 3] voxel indices (or continuous)
        world_origin: world coord of voxel (0,0,0)
        voxel_to_world: scale from voxel to planar units
        planar_axes: which of (x,y,z) form the ground plane

    Returns:
        [N, 2] planar positions
    """
    c = np.asarray(coords_xyz, dtype=np.float64)
    o = np.asarray(world_origin, dtype=np.float64).reshape(3)
    ax0, ax1 = planar_axes
    world = o[None, :] + c * float(voxel_to_world)
    return np.stack([world[:, ax0], world[:, ax1]], axis=-1)
