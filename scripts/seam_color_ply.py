"""Seam-band color soften (training-free). Does not move xyz.

Rasterizes mean SH-DC color of opaque Gaussians, blurs it, and near known
window seams pulls each Gaussian's f_dc toward the blurred field.  Complements
``dense075`` (which cuts height seams) when top-view still shows color grid.

Usage:
    python scripts/seam_color_ply.py \\
        --src outputs/flat_ablate_dense075 \\
        --out outputs/flat_ablate_dense075_seamecolor \\
        --grid 5 --overlap_ratio 0.5 --band 0.10 --sigma 0.06 --strength 0.7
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


def _nan_blur(H: np.ndarray, sigma_bins: float) -> np.ndarray:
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
        out = np.full_like(a, np.nan)
        m = den > 1e-8
        out[m] = num[m] / den[m]
        return out

    return _conv1(_conv1(H, 1), 0)


def _seam_mask(bins, *, xmin, zmin, extent, grid, stride, band):
    xs = (np.arange(bins) + 0.5) / bins * extent + xmin
    zs = (np.arange(bins) + 0.5) / bins * extent + zmin
    X, Z = np.meshgrid(xs, zs, indexing="xy")
    mask = np.zeros((bins, bins), dtype=bool)
    for ix in range(grid - 1):
        mask |= np.abs(X - (ix + 0.5) * stride) <= band
    for iy in range(grid - 1):
        mask |= np.abs(Z - (-(iy + 0.5) * stride)) <= band
    return mask


def seam_color_vertices(
    v,
    *,
    grid=5,
    tile_span=1.0,
    overlap_ratio=0.5,
    sigma=0.06,
    band=0.10,
    strength=0.7,
    bins=512,
    op_min=0.35,
):
    stride = tile_span * (1.0 - overlap_ratio)
    extent = (grid - 1) * stride + tile_span
    xmin = -0.5 * tile_span
    zmin = -(grid - 1) * stride - 0.5 * tile_span
    strength = float(np.clip(strength, 0.0, 1.0))

    x = v["x"].astype(np.float64)
    y = v["y"].astype(np.float64)
    z = v["z"].astype(np.float64)
    op = _sigmoid_opacity(v["opacity"])
    dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float64)

    C = np.full((bins, bins, 3), np.nan)
    W = np.zeros((bins, bins), dtype=np.float64)
    m = (op > op_min) & (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    xb = np.clip(((x[m] - xmin) / extent * bins).astype(np.int64), 0, bins - 1)
    zb = np.clip(((z[m] - zmin) / extent * bins).astype(np.int64), 0, bins - 1)
    w = op[m]
    np.add.at(W, (zb, xb), w)
    for c in range(3):
        acc = np.zeros((bins, bins), dtype=np.float64)
        np.add.at(acc, (zb, xb), dc[m, c] * w)
        good = W > 1e-8
        C[..., c] = np.where(good, acc / np.maximum(W, 1e-8), np.nan)

    sigma_bins = max(0.5, sigma / extent * bins)
    C_blur = np.stack([_nan_blur(C[..., c], sigma_bins) for c in range(3)], axis=-1)
    seam = _seam_mask(
        bins, xmin=xmin, zmin=zmin, extent=extent, grid=grid, stride=stride, band=band
    )
    both = np.isfinite(C).all(-1) & np.isfinite(C_blur).all(-1)
    apply = seam & both
    C_corr = C.copy()
    for c in range(3):
        C_corr[..., c][apply] = (1 - strength) * C[..., c][apply] + strength * C_blur[..., c][apply]
    delta = C_corr - C
    delta[~both] = 0

    fx = (x - xmin) / extent * bins - 0.5
    fz = (z - zmin) / extent * bins - 0.5
    x0 = np.floor(fx).astype(np.int64)
    z0 = np.floor(fz).astype(np.int64)
    x1, z1 = x0 + 1, z0 + 1
    wx, wz = fx - x0, fz - z0
    x0c, x1c = np.clip(x0, 0, bins - 1), np.clip(x1, 0, bins - 1)
    z0c, z1c = np.clip(z0, 0, bins - 1), np.clip(z1, 0, bins - 1)
    ddc = np.zeros((x.shape[0], 3), dtype=np.float64)
    for c in range(3):
        d00 = delta[z0c, x0c, c]
        d10 = delta[z0c, x1c, c]
        d01 = delta[z1c, x0c, c]
        d11 = delta[z1c, x1c, c]
        ddc[:, c] = (
            (1 - wx) * (1 - wz) * d00
            + wx * (1 - wz) * d10
            + (1 - wx) * wz * d01
            + wx * wz * d11
        )
    in_dom = (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    use = in_dom & (op > op_min * 0.5)
    out = v.copy()
    for i, name in enumerate(("f_dc_0", "f_dc_1", "f_dc_2")):
        out[name] = np.where(use, dc[:, i] + ddc[:, i], dc[:, i]).astype(v[name].dtype)
    meta = {
        "mode": "seam_color_ply",
        "grid": grid,
        "overlap_ratio": overlap_ratio,
        "sigma": sigma,
        "band": band,
        "strength": strength,
        "n_gaussians": int(out.shape[0]),
        "n_touched": int(use.sum()),
        "seam_bins": int(apply.sum()),
    }
    return out, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--tile_span", type=float, default=1.0)
    ap.add_argument("--overlap_ratio", type=float, default=0.5)
    ap.add_argument("--sigma", type=float, default=0.06)
    ap.add_argument("--band", type=float, default=0.10)
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--no_preview", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    ply_in = src / "gaussians_scene.ply" if src.is_dir() else src
    run_src = src if src.is_dir() else src.parent
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    v = np.array(PlyData.read(str(ply_in))["vertex"].data.copy())
    v2, meta = seam_color_vertices(
        v,
        grid=args.grid,
        tile_span=args.tile_span,
        overlap_ratio=args.overlap_ratio,
        sigma=args.sigma,
        band=args.band,
        strength=args.strength,
    )
    ply_out = out / "gaussians_scene.ply"
    PlyData([PlyElement.describe(v2, "vertex")]).write(str(ply_out))
    meta["src"] = str(ply_in)
    (out / "gaussians_scene_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if (run_src / "config.json").is_file():
        shutil.copy2(run_src / "config.json", out / "config.json")
    from core.slat_utils import ply_to_splat

    ply_to_splat(str(ply_out), str(out / "gaussians_scene.splat"))
    if not args.no_preview:
        try:
            from scripts.render_tile_previews import render_ply

            render_ply(
                str(ply_out),
                str(out / "previews"),
                res=800,
                views="top,high,oblique,oblique2,low,side",
                world_y_up=True,
            )
        except Exception as e:
            print(f"[seam_color] preview failed: {e}")


if __name__ == "__main__":
    main()
