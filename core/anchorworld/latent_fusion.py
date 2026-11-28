"""3D Gaussian window kernel + velocity fusion (AnchorWorld Eq.2–3).

v_t(x|y) = Σ_{j∈A(x)} W(x-c_j) v_{t,j}(x|y)  /  Σ_{j∈A(x)} W(x-c_j)
s_{t-1}  = s_t - Δt · v_t
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .window_grid import WindowSpec


def gaussian_window_kernel_3d(
    size: int = 64,
    sigma: float | None = None,
) -> np.ndarray:
    """Shared 3D Gaussian weight W inside one window, peak at center.

    Args:
        size: cube edge
        sigma: kernel std in voxels; default size/4 so half-overlap blends smoothly

    Returns:
        float32 array [size, size, size], positive, not necessarily normalized
        (normalization happens across overlapping windows in fusion).
    """
    if size <= 0:
        raise ValueError("size must be > 0")
    if sigma is None:
        sigma = size / 4.0
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    half = (size - 1) * 0.5
    axis = np.arange(size, dtype=np.float64) - half
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    # meshgrid with indexing=ij gives (z,y,x); re-stack as (x,y,z) volume convention
    # We store volumes as [X, Y, Z] to match WindowSpec origin ordering.
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    r2 = xx * xx + yy * yy + zz * zz
    w = np.exp(-r2 / (2.0 * sigma * sigma)).astype(np.float32)
    return w


def fuse_window_velocities(
    world_shape: tuple[int, int, int],
    windows: Sequence[WindowSpec],
    window_preds: Sequence[np.ndarray],
    kernel: np.ndarray | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Fuse per-window velocity predictions into a world velocity field.

    Args:
        world_shape: (Sx, Sy, Sz)
        windows: length J window specs
        window_preds: length J arrays, each shaped [size,size,size] or
            [size,size,size,C]
        kernel: local 3D Gaussian W; default gaussian_window_kernel_3d(size)
        eps: divisor floor

    Returns:
        fused velocity with same channel layout as inputs.
    """
    if len(windows) != len(window_preds):
        raise ValueError("windows / window_preds length mismatch")
    if not windows:
        raise ValueError("need at least one window")

    size = windows[0].size
    sample = np.asarray(window_preds[0])
    if sample.shape[:3] != (size, size, size):
        raise ValueError(f"pred shape {sample.shape} != ({size},{size},{size},...)")

    if kernel is None:
        kernel = gaussian_window_kernel_3d(size)
    kernel = np.asarray(kernel, dtype=np.float32)
    if kernel.shape != (size, size, size):
        raise ValueError("kernel shape mismatch")

    multi = sample.ndim == 4
    if multi:
        C = sample.shape[3]
        acc = np.zeros(world_shape + (C,), dtype=np.float64)
    else:
        acc = np.zeros(world_shape, dtype=np.float64)
    wsum = np.zeros(world_shape, dtype=np.float64)

    for win, pred in zip(windows, window_preds):
        pred_a = np.asarray(pred, dtype=np.float64)
        sx, sy, sz = win.slices()
        # Clip if window exceeds world (should not happen with our builder)
        wx = slice(0, size)
        wy = slice(0, size)
        wz = slice(0, size)
        # Handle edge case where origin placed window past boundary
        end = win.end
        sx_e = min(end[0], world_shape[0])
        sy_e = min(end[1], world_shape[1])
        sz_e = min(end[2], world_shape[2])
        dx, dy, dz = sx_e - win.origin[0], sy_e - win.origin[1], sz_e - win.origin[2]
        if dx <= 0 or dy <= 0 or dz <= 0:
            continue
        sx = slice(win.origin[0], sx_e)
        sy = slice(win.origin[1], sy_e)
        sz = slice(win.origin[2], sz_e)
        wx, wy, wz = slice(0, dx), slice(0, dy), slice(0, dz)
        kw = kernel[wx, wy, wz]
        if multi:
            acc[sx, sy, sz] += pred_a[wx, wy, wz] * kw[..., None]
        else:
            acc[sx, sy, sz] += pred_a[wx, wy, wz] * kw
        wsum[sx, sy, sz] += kw

    if multi:
        return (acc / np.maximum(wsum[..., None], eps)).astype(np.float32)
    return (acc / np.maximum(wsum, eps)).astype(np.float32)


def euler_step(latent: np.ndarray, velocity: np.ndarray, dt: float) -> np.ndarray:
    """Rectified-flow Euler update: s_{t-1} = s_t - Δt · v_t (Eq.3)."""
    return (np.asarray(latent, dtype=np.float64) - float(dt) * np.asarray(velocity, dtype=np.float64)).astype(
        latent.dtype if hasattr(latent, "dtype") else np.float32
    )


def fuse_sparse_preds(
    coords: np.ndarray,
    preds: Sequence[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    """Anchor-guided fusion on sparse features (Eq.4).

    Args:
        coords: unused (kept for API clarity), [N, 3]
        preds: K arrays each [N, C]
        weights: [N, K] per-voxel anchor weights

    Returns:
        fused [N, C]
    """
    if len(preds) == 0:
        raise ValueError("need preds")
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != len(preds):
        raise ValueError(f"weights shape {w.shape} incompatible with K={len(preds)}")
    out = None
    for k, pk in enumerate(preds):
        pk_a = np.asarray(pk, dtype=np.float64)
        term = pk_a * w[:, k : k + 1]
        out = term if out is None else out + term
    assert out is not None
    return out.astype(np.float32)
