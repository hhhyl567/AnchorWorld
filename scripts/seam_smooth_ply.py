"""Post-decode heightfield smooth along known window seams (training-free).

Rasterizes a top-surface height map from opaque Gaussians, blurs it, and near
window Voronoi seams replaces the local height with a blend toward the blur.
Each Gaussian's PLY ``y`` is shifted by the interpolated δ(x,z).  Does not
touch color / opacity / scale — only geometric steps at decode ownership cuts.

Usage:
    python scripts/seam_smooth_ply.py \\
        --src outputs/.../gaussians_scene.ply \\
        --out outputs/..._seamsmooth \\
        --grid 5 --overlap_ratio 0.5 --sigma 0.06 --band 0.08 --strength 1.0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Import the real CUDA rasterizer *before* core._env (which may stub it when
# the package is missing in a different env).
try:
    from diff_gaussian_rasterization import (  # noqa: F401
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
except Exception:
    GaussianRasterizationSettings = None  # type: ignore

from core import _env  # noqa: F401 — MorphAny3D / trellis path

from plyfile import PlyData, PlyElement


def _sigmoid_opacity(op: np.ndarray) -> np.ndarray:
    x = op.astype(np.float64)
    out = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    return np.where(np.isfinite(out), out, (x > 0).astype(np.float64))


def _raster_height(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    op: np.ndarray,
    *,
    xmin: float,
    zmin: float,
    extent: float,
    bins: int,
    op_min: float,
    q: float,
) -> tuple[np.ndarray, np.ndarray]:
    m = (
        (op > op_min)
        & (x >= xmin)
        & (x < xmin + extent)
        & (z >= zmin)
        & (z < zmin + extent)
    )
    H = np.full((bins, bins), np.nan, dtype=np.float64)
    C = np.zeros((bins, bins), dtype=np.int32)
    if not np.any(m):
        return H, C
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
        C[k // bins, k % bins] = int(c)
        start += int(c)
    return H, C


def _nan_gaussian_blur(H: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Separable Gaussian blur that ignores NaNs (normalized by valid mass)."""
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


def _seam_mask(
    bins: int,
    *,
    xmin: float,
    zmin: float,
    extent: float,
    grid: int,
    stride: float,
    band: float,
) -> np.ndarray:
    """True near planar Voronoi seams between half-overlap (or general) windows."""
    xs = (np.arange(bins) + 0.5) / bins * extent + xmin
    zs = (np.arange(bins) + 0.5) / bins * extent + zmin
    X, Z = np.meshgrid(xs, zs, indexing="xy")  # X[row=z?, ...] — use ij carefully
    # meshgrid indexing='xy' → X shape (len(zs), len(xs)) with X[j,i]=xs[i]
    mask = np.zeros((bins, bins), dtype=bool)
    # column seams (const PLY x): midpoints between window centers ix and ix+1
    for ix in range(grid - 1):
        seam = (ix + 0.5) * stride
        mask |= np.abs(X - seam) <= band
    # row seams (const PLY z): centers at -iy*stride, midpoint -(iy+0.5)*stride
    for iy in range(grid - 1):
        seam = -(iy + 0.5) * stride
        mask |= np.abs(Z - seam) <= band
    return mask


def seam_smooth_vertices(
    v: np.ndarray,
    *,
    grid: int = 5,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    sigma: float = 0.06,
    band: float = 0.08,
    strength: float = 1.0,
    bins: int = 512,
    op_min: float = 0.35,
    q: float = 90.0,
) -> tuple[np.ndarray, dict]:
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0, 1)")
    if band <= 0 or sigma <= 0:
        raise ValueError("band and sigma must be > 0")
    strength = float(np.clip(strength, 0.0, 1.0))
    stride = tile_span * (1.0 - overlap_ratio)
    extent = (grid - 1) * stride + tile_span
    xmin = -0.5 * tile_span
    zmin = -(grid - 1) * stride - 0.5 * tile_span

    x = v["x"].astype(np.float64)
    y = v["y"].astype(np.float64)
    z = v["z"].astype(np.float64)
    op = _sigmoid_opacity(v["opacity"])

    H, C = _raster_height(
        x, y, z, op, xmin=xmin, zmin=zmin, extent=extent, bins=bins, op_min=op_min, q=q
    )
    sigma_bins = max(0.5, sigma / extent * bins)
    H_blur = _nan_gaussian_blur(H, sigma_bins)
    seam = _seam_mask(
        bins,
        xmin=xmin,
        zmin=zmin,
        extent=extent,
        grid=grid,
        stride=stride,
        band=band,
    )
    both = np.isfinite(H) & np.isfinite(H_blur)
    apply = seam & both
    H_corr = H.copy()
    H_corr[apply] = (1.0 - strength) * H[apply] + strength * H_blur[apply]
    delta = np.zeros_like(H)
    delta[both] = H_corr[both] - H[both]

    # Bilinear sample δ at each Gaussian (x,z)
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
    # If a corner is 0 outside seam, fine — δ is 0 there
    dy = (
        (1 - wx) * (1 - wz) * d00
        + wx * (1 - wz) * d10
        + (1 - wx) * wz * d01
        + wx * wz * d11
    )
    # Only shift opaque-ish points that landed in the raster domain
    in_dom = (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    shift = np.where(in_dom & (op > op_min * 0.5), dy, 0.0)

    out = v.copy()
    out["y"] = (y + shift).astype(v["y"].dtype)
    meta = {
        "mode": "seam_smooth_ply",
        "grid": grid,
        "tile_span": tile_span,
        "overlap_ratio": overlap_ratio,
        "stride": stride,
        "sigma": sigma,
        "band": band,
        "strength": strength,
        "bins": bins,
        "op_min": op_min,
        "q": q,
        "n_gaussians": int(out.shape[0]),
        "n_shifted": int(np.count_nonzero(np.abs(shift) > 1e-8)),
        "shift_abs_mean": float(np.abs(shift[np.abs(shift) > 1e-8]).mean())
        if np.any(np.abs(shift) > 1e-8)
        else 0.0,
        "shift_abs_max": float(np.abs(shift).max()),
        "seam_bins": int(apply.sum()),
        "height_valid_bins": int(both.sum()),
        "occupancy_bins": int((C > 0).sum()),
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="input gaussians_scene.ply or run dir")
    ap.add_argument("--out", required=True, help="output run directory")
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--tile_span", type=float, default=1.0)
    ap.add_argument("--overlap_ratio", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=0.06, help="blur std in tile units")
    ap.add_argument("--band", type=float, default=0.08, help="seam half-width in tile units")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--bins", type=int, default=512)
    ap.add_argument("--op_min", type=float, default=0.35)
    ap.add_argument("--no_preview", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    if src.is_dir():
        ply_in = src / "gaussians_scene.ply"
        run_src = src
    else:
        ply_in = src
        run_src = src.parent
    if not ply_in.is_file():
        raise SystemExit(f"missing {ply_in}")

    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    ply = PlyData.read(str(ply_in))
    v = np.array(ply["vertex"].data.copy())
    v2, meta = seam_smooth_vertices(
        v,
        grid=args.grid,
        tile_span=args.tile_span,
        overlap_ratio=args.overlap_ratio,
        sigma=args.sigma,
        band=args.band,
        strength=args.strength,
        bins=args.bins,
        op_min=args.op_min,
    )
    ply_out = out / "gaussians_scene.ply"
    PlyData([PlyElement.describe(v2, "vertex")]).write(str(ply_out))
    meta["src"] = str(ply_in)
    (out / "gaussians_scene_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

    cfg = run_src / "config.json"
    if cfg.is_file():
        shutil.copy2(cfg, out / "config.json")

    from core.slat_utils import ply_to_splat

    splat = out / "gaussians_scene.splat"
    ply_to_splat(str(ply_out), str(splat))
    print(f"[seam_smooth] splat → {splat}")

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
            print(f"[seam_smooth] previews → {out / 'previews'}")
        except Exception as e:
            print(f"[seam_smooth] preview failed (PLY/splat ok): {e}")


if __name__ == "__main__":
    main()
