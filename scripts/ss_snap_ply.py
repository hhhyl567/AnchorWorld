"""Snap decoded Gaussian surface heights to the continuous SS occupancy field.

Shared Multidiffusion SLAT/SS is already continuous; GS decode re-introduces
height steps.  This post-process builds a smooth top-surface heightfield from
``world_coords.pt`` (sparse-structure voxels), compares it to the Gaussian
top surface, and shifts opaque Gaussians' PLY ``y`` toward the SS surface
inside a narrow vertical band around the current top.

Training-free.  Appearance (color/opacity/scale) unchanged.

Usage:
    python scripts/ss_snap_ply.py \\
        --run outputs/..._seamcenter_b8_seed42 \\
        --out outputs/..._sssnap \\
        --strength 0.85 --band_y 0.08
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings  # noqa: F401
except Exception:
    pass
from core import _env  # noqa: F401
from plyfile import PlyData, PlyElement


def _sigmoid_opacity(op: np.ndarray) -> np.ndarray:
    x = op.astype(np.float64)
    out = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return np.where(np.isfinite(out), out, (x > 0).astype(np.float64))


def _nan_gaussian_blur(H: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0:
        return H.copy()
    rad = max(1, int(np.ceil(3.0 * sigma_bins)))
    t = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma_bins) ** 2)
    k /= k.sum()

    def _conv1(a: np.ndarray, axis: int) -> np.ndarray:
        valid = np.isfinite(a).astype(np.float64)
        filled = np.where(np.isfinite(a), a, 0.0)
        num = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis, filled)
        den = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis, valid)
        out = np.full_like(a, np.nan, dtype=np.float64)
        m = den > 1e-8
        out[m] = num[m] / den[m]
        return out

    return _conv1(_conv1(H, 1), 0)


def ss_heightfield(
    coords: torch.Tensor,
    *,
    window_size: int = 64,
    tile_span: float = 1.0,
    flip_y: bool = True,
    bins: int = 512,
) -> tuple[np.ndarray, float, float, float]:
    """Return H[z_bin, x_bin] = PLY y of top SS surface, plus xmin,zmin,extent."""
    xyz = coords[:, 1:].detach().cpu().numpy().astype(np.float64)
    vx, vy, vz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    y_sign = -1.0 if flip_y else 1.0
    # Continuous world placement (independent of which 64-window decoded them).
    ply_x = (vx + 0.5) / window_size * tile_span - 0.5 * tile_span
    ply_z = -((vy + 0.5) / window_size * tile_span - 0.5 * tile_span)
    ply_y = ((vz + 0.5) / window_size * tile_span - 0.5 * tile_span) * y_sign

    xmin = float(ply_x.min())
    zmin = float(ply_z.min())
    xmax = float(ply_x.max())
    zmax = float(ply_z.max())
    extent = max(xmax - xmin, zmax - zmin) + 1e-6

    xb = np.clip(((ply_x - xmin) / extent * bins).astype(np.int64), 0, bins - 1)
    zb = np.clip(((ply_z - zmin) / extent * bins).astype(np.int64), 0, bins - 1)
    H = np.full((bins, bins), np.nan, dtype=np.float64)
    # Top surface = max PLY y per column (flip_y makes "up" positive or negative;
    # use the extreme toward +world-up).
    key = zb * bins + xb
    order = np.argsort(key, kind="stable")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = ply_y[order]
    start = 0
    for k, c in zip(keys, counts):
        block = ys[start : start + c]
        H[k // bins, k % bins] = np.max(block) if y_sign > 0 else np.min(block)
        start += int(c)
    return H, xmin, zmin, extent


def gs_heightfield(
    x, y, z, op, *, xmin, zmin, extent, bins, op_min, q
) -> np.ndarray:
    m = (
        (op > op_min)
        & (x >= xmin)
        & (x < xmin + extent)
        & (z >= zmin)
        & (z < zmin + extent)
    )
    H = np.full((bins, bins), np.nan, dtype=np.float64)
    if not np.any(m):
        return H
    xb = np.clip(((x[m] - xmin) / extent * bins).astype(np.int64), 0, bins - 1)
    zb = np.clip(((z[m] - zmin) / extent * bins).astype(np.int64), 0, bins - 1)
    key = zb * bins + xb
    order = np.argsort(key, kind="stable")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = y[m][order]
    start = 0
    for k, c in zip(keys, counts):
        if c >= 3:
            H[k // bins, k % bins] = np.percentile(ys[start : start + c], q)
        start += int(c)
    return H


def ss_snap_vertices(
    v: np.ndarray,
    coords: torch.Tensor,
    *,
    window_size: int = 64,
    tile_span: float = 1.0,
    flip_y: bool = True,
    strength: float = 0.85,
    band_y: float = 0.08,
    sigma: float = 0.05,
    bins: int = 512,
    op_min: float = 0.35,
    q: float = 90.0,
) -> tuple[np.ndarray, dict]:
    strength = float(np.clip(strength, 0.0, 1.0))
    H_ss, xmin, zmin, extent = ss_heightfield(
        coords, window_size=window_size, tile_span=tile_span, flip_y=flip_y, bins=bins
    )
    x = v["x"].astype(np.float64)
    y = v["y"].astype(np.float64)
    z = v["z"].astype(np.float64)
    op = _sigmoid_opacity(v["opacity"])
    H_gs = gs_heightfield(
        x, y, z, op, xmin=xmin, zmin=zmin, extent=extent, bins=bins, op_min=op_min, q=q
    )
    sigma_bins = max(0.5, sigma / extent * bins)
    H_ss_s = _nan_gaussian_blur(H_ss, sigma_bins)
    H_gs_s = _nan_gaussian_blur(H_gs, sigma_bins)
    both = np.isfinite(H_ss_s) & np.isfinite(H_gs_s)
    delta = np.zeros_like(H_ss_s)
    delta[both] = H_ss_s[both] - H_gs_s[both]

    fx = (x - xmin) / extent * bins - 0.5
    fz = (z - zmin) / extent * bins - 0.5
    x0 = np.floor(fx).astype(np.int64)
    z0 = np.floor(fz).astype(np.int64)
    x1 = x0 + 1
    z1 = z0 + 1
    wx = fx - x0
    wz = fz - z0
    x0c = np.clip(x0, 0, bins - 1)
    x1c = np.clip(x1, 0, bins - 1)
    z0c = np.clip(z0, 0, bins - 1)
    z1c = np.clip(z1, 0, bins - 1)
    d00 = delta[z0c, x0c]
    d10 = delta[z0c, x1c]
    d01 = delta[z1c, x0c]
    d11 = delta[z1c, x1c]
    dy = (
        (1 - wx) * (1 - wz) * d00
        + wx * (1 - wz) * d10
        + (1 - wx) * wz * d01
        + wx * wz * d11
    )

    # Only move points near the current top surface so building façades / underhangs stay.
    H_gs_pt = (
        (1 - wx) * (1 - wz) * H_gs_s[z0c, x0c]
        + wx * (1 - wz) * H_gs_s[z0c, x1c]
        + (1 - wx) * wz * H_gs_s[z1c, x0c]
        + wx * wz * H_gs_s[z1c, x1c]
    )
    near_top = np.abs(y - H_gs_pt) <= band_y
    in_dom = (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    apply = in_dom & (op > op_min * 0.5) & near_top & np.isfinite(dy)
    shift = np.where(apply, strength * dy, 0.0)

    out = v.copy()
    out["y"] = (y + shift).astype(v["y"].dtype)
    meta = {
        "mode": "ss_snap_ply",
        "strength": strength,
        "band_y": band_y,
        "sigma": sigma,
        "bins": bins,
        "n_gaussians": int(out.shape[0]),
        "n_shifted": int(np.count_nonzero(np.abs(shift) > 1e-8)),
        "shift_abs_mean": float(np.abs(shift[np.abs(shift) > 1e-8]).mean())
        if np.any(np.abs(shift) > 1e-8)
        else 0.0,
        "shift_abs_max": float(np.abs(shift).max()),
        "delta_abs_mean": float(np.abs(delta[both]).mean()) if both.any() else 0.0,
        "ss_valid_bins": int(np.isfinite(H_ss).sum()),
        "gs_valid_bins": int(np.isfinite(H_gs).sum()),
        "both_bins": int(both.sum()),
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="run dir with gaussians_scene.ply + cache/world_coords.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window_size", type=int, default=64)
    ap.add_argument("--tile_span", type=float, default=1.0)
    ap.add_argument("--flip_y", action="store_true", default=True)
    ap.add_argument("--no_flip_y", action="store_true")
    ap.add_argument("--strength", type=float, default=0.85)
    ap.add_argument("--band_y", type=float, default=0.08)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--bins", type=int, default=512)
    ap.add_argument("--no_preview", action="store_true")
    args = ap.parse_args()
    flip_y = not args.no_flip_y

    run = Path(args.run)
    if not run.is_absolute():
        run = _ROOT / run
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    ply_in = run / "gaussians_scene.ply"
    coords_path = run / "cache" / "world_coords.pt"
    if not ply_in.is_file():
        raise SystemExit(f"missing {ply_in}")
    if not coords_path.is_file():
        raise SystemExit(f"missing {coords_path}")

    coords = torch.load(coords_path, map_location="cpu", weights_only=True)
    ply = PlyData.read(str(ply_in))
    v = np.array(ply["vertex"].data.copy())
    v2, meta = ss_snap_vertices(
        v,
        coords,
        window_size=args.window_size,
        tile_span=args.tile_span,
        flip_y=flip_y,
        strength=args.strength,
        band_y=args.band_y,
        sigma=args.sigma,
        bins=args.bins,
    )
    ply_out = out / "gaussians_scene.ply"
    PlyData([PlyElement.describe(v2, "vertex")]).write(str(ply_out))
    meta["src"] = str(ply_in)
    (out / "gaussians_scene_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

    if (run / "config.json").is_file():
        shutil.copy2(run / "config.json", out / "config.json")
    (out / "cache").mkdir(exist_ok=True)
    shutil.copy2(coords_path, out / "cache" / "world_coords.pt")

    from core.slat_utils import ply_to_splat

    ply_to_splat(str(ply_out), str(out / "gaussians_scene.splat"))
    if not args.no_preview:
        try:
            from scripts.render_tile_previews import render_ply

            render_ply(
                str(ply_out),
                str(out / "previews"),
                res=800,
                views="top,high,oblique,oblique2,low,side,side_neg,front,back",
                world_y_up=True,
            )
            print(f"[ss_snap] previews → {out / 'previews'}")
        except Exception as e:
            print(f"[ss_snap] preview failed: {e}")


if __name__ == "__main__":
    main()
