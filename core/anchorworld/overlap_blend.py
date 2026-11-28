"""Overlap-aware Gaussian / PLY fusion with 3D window kernel W (Eq.2 post-decode)."""

from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np

from core.anchorworld.latent_fusion import gaussian_window_kernel_3d
from core.anchorworld.window_grid import WindowSpec


# TRELLIS local gaussian coords live roughly in [-0.5, 0.5]^3
LOCAL_HALF = 0.5


def _load_ply_vertices(path: str) -> np.ndarray:
    from plyfile import PlyData

    ply = PlyData.read(path)
    return np.array(ply["vertex"].data.copy())


def _save_ply_vertices(path: str, v: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

    el = PlyElement.describe(v, "vertex")
    PlyData([el]).write(path)


def transform_gaussian_vertices(
    vertices: np.ndarray,
    transform: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply a uniform-scale orthogonal transform to a Gaussian PLY vertex array."""
    from scipy.spatial.transform import Rotation

    a = np.asarray(transform, dtype=np.float64)
    if a.shape != (3, 3):
        raise ValueError("transform must have shape (3, 3)")
    metric = a.T @ a
    scale_sq = float(np.trace(metric) / 3.0)
    if scale_sq <= 0.0 or not np.allclose(metric, scale_sq * np.eye(3), atol=1e-10):
        raise ValueError("transform must be a nonzero uniform-scale orthogonal transform")

    out = vertices.copy()
    xyz = np.stack([out["x"], out["y"], out["z"]], axis=1).astype(np.float64)
    xyz = xyz @ a.T + np.asarray(translation, dtype=np.float64)
    for axis, name in enumerate(("x", "y", "z")):
        out[name] = xyz[:, axis].astype(out[name].dtype)

    log_scale = np.stack([out[f"scale_{i}"] for i in range(3)], axis=1)
    log_scale = log_scale + np.log(np.sqrt(scale_sq))
    for i in range(3):
        out[f"scale_{i}"] = log_scale[:, i].astype(out[f"scale_{i}"].dtype)

    quat = np.stack([out[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    quat = quat / np.maximum(norm, 1e-12)
    local_rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    world_rot = (a / np.sqrt(scale_sq)) @ local_rot
    quat = Rotation.from_matrix(world_rot).as_quat()[:, [3, 0, 1, 2]]
    for i in range(4):
        out[f"rot_{i}"] = quat[:, i].astype(out[f"rot_{i}"].dtype)
    return out


def _local_gaussian_weight(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    sigma: float = 0.25,
) -> np.ndarray:
    """W in local TRELLIS cube coords; peak at origin, falls toward faces."""
    r2 = x * x + y * y + z * z
    return np.exp(-r2 / (2.0 * sigma * sigma)).astype(np.float32)


def fuse_overlapping_window_plys(
    window_dirs: Sequence[str],
    windows: Sequence[WindowSpec],
    out_ply: str,
    *,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    kernel_sigma_local: float = 0.28,
    opacity_logit_scale: float = 2.5,
    flip_y: bool = True,
) -> str:
    """Translate + opacity-modulate each window PLY, then concat.

    Window lattice stride in world units = tile_span * (1 - overlap_ratio).
    Local gaussian coords are scaled so the TRELLIS cube [-0.5,0.5] maps to
    tile_span in PLY x/z (and y keeps the height scale of the cube).

    Voxel windows tile the model ground plane (x, y); Gaussian save_ply maps
    model (x, y, z) → PLY (x, -z, y), so grid ix offsets PLY x and grid iy
    offsets PLY z with a negative sign. ``flip_y`` (vertical = model z =
    PLY y) negates y so terrain faces +y in the renderer.
    """
    if len(window_dirs) != len(windows):
        raise ValueError("window_dirs / windows length mismatch")

    stride = tile_span * (1.0 - overlap_ratio)
    # TRELLIS default: object in [-0.5,0.5]; SynCity places tile centers 1.0 apart.
    # With overlap, centers are `stride` apart; cube still spans ~tile_span.
    y_sign = np.float32(-1.0 if flip_y else 1.0)
    parts = []
    for d, win in zip(window_dirs, windows):
        ply = os.path.join(d, "mesh.ply")
        if not os.path.exists(ply):
            raise FileNotFoundError(ply)
        v = _load_ply_vertices(ply)
        ix, iy, _ = win.grid_index
        tx = float(ix) * stride
        # save_ply maps model y → -PLY z, hence the negative iy offset.
        tz = -float(iy) * stride

        w = _local_gaussian_weight(v["x"], v["y"], v["z"], sigma=kernel_sigma_local)
        # Convert weight in (0,1] to opacity logit attenuation toward edges
        # Keep center (~w=1) untouched; edges lowered.
        v = v.copy()
        v["opacity"] = v["opacity"] - (1.0 - w).astype(v["opacity"].dtype) * np.float32(opacity_logit_scale)
        transform = np.diag([tile_span, tile_span * y_sign, -tile_span])
        v = transform_gaussian_vertices(v, transform, np.array([tx, 0.0, tz]))
        parts.append(v)

    if not parts:
        raise RuntimeError("no window PLYs to fuse")
    merged = np.concatenate(parts, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(out_ply)) or ".", exist_ok=True)
    _save_ply_vertices(out_ply, merged)

    meta = {
        "num_windows": len(windows),
        "stride": stride,
        "tile_span": tile_span,
        "overlap_ratio": overlap_ratio,
        "kernel_sigma_local": kernel_sigma_local,
        "flip_y": flip_y,
        "num_gaussians": int(merged.shape[0]),
    }
    with open(os.path.splitext(out_ply)[0] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return out_ply


def simulate_dense_multidiffusion_step(
    latent: np.ndarray,
    model_fn,
    windows: Sequence[WindowSpec],
    dt: float,
    kernel: np.ndarray | None = None,
) -> np.ndarray:
    """One numpy RF step with Eq.2 window fusion (test / dry-run helper).

    ``model_fn(local_crop) -> local_velocity`` with same shape as crop.
    """
    from .latent_fusion import euler_step, fuse_window_velocities, gaussian_window_kernel_3d

    size = windows[0].size
    if kernel is None:
        kernel = gaussian_window_kernel_3d(size)
    preds = []
    for win in windows:
        sx, sy, sz = win.slices()
        crop = latent[sx, sy, sz]
        preds.append(np.asarray(model_fn(crop, win), dtype=np.float32))
    vel = fuse_window_velocities(latent.shape[:3], windows, preds, kernel=kernel)
    return euler_step(latent, vel, dt)
